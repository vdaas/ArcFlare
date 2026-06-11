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
        for (size_t i = 0; i < N; ++i)
            for (int d = 0; d < D_; ++d)
                mean_[d] += data[i*D_+d];
        for (int d = 0; d < D_; ++d) mean_[d] /= (float)N;

        std::vector<double> cov((size_t)D_ * D_, 0.0);
        for (size_t i = 0; i < N; ++i) {
            for (int a = 0; a < D_; ++a) {
                float xa = data[i*D_+a] - mean_[a];
                for (int b = a; b < D_; ++b) {
                    cov[a*D_+b] += xa * (double)(data[i*D_+b] - mean_[b]);
                }
            }
        }
        double inv_N = 1.0 / N;
        for (int a = 0; a < D_; ++a)
            for (int b = a; b < D_; ++b) {
                cov[a*D_+b] *= inv_N;
                cov[b*D_+a]  = cov[a*D_+b];
            }

        std::mt19937_64 rng(seed_);
        std::vector<float> v(D_), Av(D_);

        for (int k = 0; k < top_k_; ++k) {
            for (int d = 0; d < D_; ++d)
                v[d] = (float)((int)(rng() % 1000) - 500);
            normalize(v);

            float prev_lambda = -1.f;
            for (int iter = 0; iter < 300; ++iter) {
                for (int d = 0; d < D_; ++d) {
                    double s = 0.0;
                    for (int j = 0; j < D_; ++j) s += cov[d*D_+j] * v[j];
                    Av[d] = (float)s;
                }
                for (int j = 0; j < k; ++j) {
                    float dot = 0.f;
                    const float* ej = components_.data() + j * D_;
                    for (int d = 0; d < D_; ++d) dot += Av[d] * ej[d];
                    for (int d = 0; d < D_; ++d) Av[d] -= dot * ej[d];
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
            float dot = 0.f;
            const float* comp = components_.data() + k * D_;
            for (int d = 0; d < D_; ++d) dot += (x[d] - mean_[d]) * comp[d];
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
