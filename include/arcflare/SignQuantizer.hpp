// include/arcflare/SignQuantizer.hpp
// SignQuantizer: PCA rotation + 2-bit sign/magnitude encoding + tau calibration.
//
// Pipeline: L2-normalize input → multiply by rotation matrix → threshold at 0 (sign)
//           and tau_raw = tau_normalized * sigma (magnitude).
//
// Plane A (sign):      bit i = 1 iff rotated[i] < 0
// Plane B (magnitude): bit i = 1 iff |rotated[i]| > tau_raw
#pragma once

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "arcflare/BinaryIO.hpp"
#include "arcflare/SIMDUtils.hpp"
#include "arcflare/SignDistance.hpp"
#include "arcflare/MetricType.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <numbers>
#include <ostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace ArcFlare {

class SignQuantizer {
public:
    SignQuantizer() : dim_(0), words_(0), tau_(0.0f), sigma_(1.0f) {}

    // Initialize for the given dimension. Must call before any other method.
    // dim must be positive.
    void init(int dim) {
        assert(dim > 0 && "Dimension must be positive");
        dim_ = dim;
        words_ = (dim + 63) / 64; // ceil to cover all bits
        tau_ = 0.0f;
        sigma_ = 1.0f;
        rotation_.clear();
    }

    // Use identity rotation (no rotation). Useful for testing.
    // WARNING: do NOT use with non-negative input vectors (e.g. SIFT histograms).
    // All sign bits will be 0, making sign distance always 0.
    void setIdentityRotation() {
        rotation_.assign(static_cast<size_t>(dim_) * dim_, 0.0f);
        for (int i = 0; i < dim_; i++) rotation_[static_cast<size_t>(i) * dim_ + i] = 1.0f;
    }

    // Random orthogonal rotation via Gram-Schmidt on a random Gaussian matrix.
    // Mixes all dimensions, making sign bits informative even for non-negative
    // inputs (e.g. SIFT histograms after L2 normalization).
    // O(D³) to generate (once at index build time), O(D²) to apply per encode.
    void setRandomRotation(uint32_t seed = 42) {
        const int D = dim_;
        // Fill with iid N(0,1) entries
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> M(static_cast<size_t>(D) * D);
        for (auto& v : M) v = nd(rng);
        // Gram-Schmidt orthogonalization (row-wise)
        rotation_.resize(static_cast<size_t>(D) * D);
        for (int i = 0; i < D; ++i) {
            // Copy row i from M
            float* ri = rotation_.data() + static_cast<size_t>(i) * D;
            std::copy(M.begin() + static_cast<size_t>(i) * D, M.begin() + static_cast<size_t>(i + 1) * D, ri);
            // Subtract projections onto already-orthogonalized rows
            for (int j = 0; j < i; ++j) {
                const float* rj = rotation_.data() + static_cast<size_t>(j) * D;
                const float dot = ip_f32(rj, ri, D);
#if defined(__AVX512F__)
                {
                    __m512 vd = _mm512_set1_ps(dot);
                    int k = 0;
                    for (; k + 16 <= D; k += 16)
                        _mm512_storeu_ps(ri + k,
                                         _mm512_fnmadd_ps(vd, _mm512_loadu_ps(rj + k), _mm512_loadu_ps(ri + k)));
#if defined(__FMA__)
                    {
                        __m256 vd8 = _mm256_set1_ps(dot);
                        for (; k + 8 <= D; k += 8)
                            _mm256_storeu_ps(ri + k,
                                             _mm256_fnmadd_ps(vd8, _mm256_loadu_ps(rj + k), _mm256_loadu_ps(ri + k)));
                    }
                    {
                        __m128 vd4 = _mm_set1_ps(dot);
                        for (; k + 4 <= D; k += 4)
                            _mm_storeu_ps(ri + k, _mm_fnmadd_ps(vd4, _mm_loadu_ps(rj + k), _mm_loadu_ps(ri + k)));
                    }
#endif
                    for (; k < D; ++k) ri[k] -= dot * rj[k];
                }
#elif defined(__AVX__)
                {
                    __m256 vd = _mm256_set1_ps(dot);
                    int k = 0;
                    for (; k + 8 <= D; k += 8)
                        _mm256_storeu_ps(ri + k, af_fnmadd256(vd, _mm256_loadu_ps(rj + k), _mm256_loadu_ps(ri + k)));
                    for (; k < D; ++k) ri[k] -= dot * rj[k];
                }
#else
                for (int k = 0; k < D; ++k) ri[k] -= dot * rj[k];
#endif
            }
            // Normalize row i
            const float norm2 = norm_sq_f32(ri, D);
            if (norm2 > 1e-12f) {
                float inv = 1.0f / std::sqrt(norm2);
#if defined(__AVX512F__)
                {
                    __m512 vinv = _mm512_set1_ps(inv);
                    int k = 0;
                    for (; k + 16 <= D; k += 16) _mm512_storeu_ps(ri + k, _mm512_mul_ps(_mm512_loadu_ps(ri + k), vinv));
                    {
                        __m256 vi8 = _mm256_set1_ps(inv);
                        for (; k + 8 <= D; k += 8)
                            _mm256_storeu_ps(ri + k, _mm256_mul_ps(_mm256_loadu_ps(ri + k), vi8));
                    }
                    {
                        __m128 vi4 = _mm_set1_ps(inv);
                        for (; k + 4 <= D; k += 4) _mm_storeu_ps(ri + k, _mm_mul_ps(_mm_loadu_ps(ri + k), vi4));
                    }
                    for (; k < D; ++k) ri[k] *= inv;
                }
#elif defined(__AVX__)
                {
                    __m256 vinv = _mm256_set1_ps(inv);
                    int k = 0;
                    for (; k + 8 <= D; k += 8) _mm256_storeu_ps(ri + k, _mm256_mul_ps(_mm256_loadu_ps(ri + k), vinv));
                    {
                        __m128 vi4 = _mm_set1_ps(inv);
                        for (; k + 4 <= D; k += 4) _mm_storeu_ps(ri + k, _mm_mul_ps(_mm_loadu_ps(ri + k), vi4));
                    }
                    for (; k < D; ++k) ri[k] *= inv;
                }
#else
                for (int k = 0; k < D; ++k) ri[k] *= inv;
#endif
            }
        }
    }

    void setTau(float tau_normalized) { tau_ = tau_normalized; }

    int dim() const { return dim_; }
    int words() const { return words_; }
    float tau() const { return tau_; }

    // Encode a raw float vector into sign signature (interleaved layout).
    // Input:  raw float vector of length dim_.
    // Output: out_bq must point to 2*words_ uint64_t.
    //         out_bq[i*2]   = sign-plane word i
    //         out_bq[i*2+1] = magnitude-plane word i
    void encode(const float* raw, uint64_t* out_bq) const {
        thread_local std::vector<float> rotated;
        rotated.resize(dim_);
        applyNormalizeAndRotate(raw, rotated.data());

        const float tau_raw = tau_ * sigma_;
        std::memset(out_bq, 0, static_cast<size_t>(words_) * 2 * sizeof(uint64_t));
#if defined(__AVX512F__)
        // _mm512_cmp_ps_mask extracts 16 comparison results as a __mmask16 in one instruction.
        // 4 masks × 16 bits = 64 bits fills each uint64 word pair; scalar tail handles dim_ % 16 != 0.
        const __m512 vzero = _mm512_setzero_ps();
        const __m512 vtau = _mm512_set1_ps(tau_raw);
        int i = 0;
        for (; i + 16 <= dim_; i += 16) {
            __m512 v = _mm512_loadu_ps(rotated.data() + i);
            __mmask16 sm = _mm512_cmp_ps_mask(v, vzero, _CMP_LT_OS);               // v < 0
            __mmask16 mm = _mm512_cmp_ps_mask(_mm512_abs_ps(v), vtau, _CMP_GT_OS); // |v| > tau
            int word = i / 64, bit = i % 64;
            out_bq[word * 2] |= (uint64_t)(uint16_t)sm << bit;
            out_bq[word * 2 + 1] |= (uint64_t)(uint16_t)mm << bit;
        }
        for (; i < dim_; ++i) {
            float x = rotated[i];
            if (x < 0.0f) out_bq[i / 64 * 2] |= (uint64_t(1) << (i % 64));                  // sign word
            if (std::abs(x) > tau_raw) out_bq[i / 64 * 2 + 1] |= (uint64_t(1) << (i % 64)); // mag word
        }
#elif defined(__AVX2__)
        const __m256 vzero = _mm256_setzero_ps();
        const __m256 vtau = _mm256_set1_ps(tau_raw);
        const __m256 vsign = _mm256_set1_ps(-0.0f);
        int i = 0;
        for (; i + 8 <= dim_; i += 8) {
            const __m256 v = _mm256_loadu_ps(rotated.data() + i);
            const __m256 vabs = _mm256_andnot_ps(vsign, v);
            const uint32_t sm = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(v, vzero, _CMP_LT_OS)));
            const uint32_t mm = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_cmp_ps(vabs, vtau, _CMP_GT_OS)));
            const int word = i / 64, bit = i % 64;
            out_bq[word * 2] |= static_cast<uint64_t>(sm) << bit;
            out_bq[word * 2 + 1] |= static_cast<uint64_t>(mm) << bit;
        }
        for (; i < dim_; ++i) {
            float x = rotated[i];
            if (x < 0.0f) out_bq[i / 64 * 2] |= (uint64_t(1) << (i % 64));                  // sign word
            if (std::abs(x) > tau_raw) out_bq[i / 64 * 2 + 1] |= (uint64_t(1) << (i % 64)); // mag word
        }
#else
        for (int i = 0; i < dim_; i++) {
            float x = rotated[i];
            if (x < 0.0f) out_bq[i / 64 * 2] |= (uint64_t(1) << (i % 64));                  // sign word
            if (std::abs(x) > tau_raw) out_bq[i / 64 * 2 + 1] |= (uint64_t(1) << (i % 64)); // mag word
        }
#endif
    }

    // Calibrate tau empirically from a sample of vector pairs.
    // metric: MetricType::InnerProduct (cosine) or MetricType::L2.
    // Sets sigma_ from component distribution, then tau_ to 99th-percentile of
    // |signDist - δ_true| errors measured with an initial tau=0.5 probe.
    void calibrateTau(const std::vector<const float*>& vecs, int n_sample_pairs, ArcFlare::MetricType metric) {
        if (static_cast<int>(vecs.size()) < 2 || n_sample_pairs <= 0) return;
        // Pair count in 64-bit: n*(n-1)/2 overflows int32 for n >= 46342, which is
        // signed-overflow UB — GCC codegen yields a negative count and a huge
        // errors.reserve() → std::bad_alloc for any calibration sample >= 50k.
        const int64_t max_pairs = static_cast<int64_t>(vecs.size()) * (static_cast<int64_t>(vecs.size()) - 1) / 2;
        if (static_cast<int64_t>(n_sample_pairs) > max_pairs) n_sample_pairs = static_cast<int>(max_pairs);

        std::mt19937 rng(42);
        std::uniform_int_distribution<int> pick(0, static_cast<int>(vecs.size()) - 1);

        // --- Estimate sigma from sample of rotated components ---
        thread_local std::vector<float> rotated_buf;
        rotated_buf.resize(dim_);

        int n_vecs_sample = std::min(1000, static_cast<int>(vecs.size()));
        double sum_abs = 0.0;
        for (int s = 0; s < n_vecs_sample; s++) {
            int idx = pick(rng);
            applyNormalizeAndRotate(vecs[idx], rotated_buf.data());
            for (int i = 0; i < dim_; i++) sum_abs += std::abs(rotated_buf[i]);
        }
        const size_t n_components = static_cast<size_t>(n_vecs_sample) * static_cast<size_t>(dim_);
        // E[|N(0,σ²)|] = σ·sqrt(2/π)  →  σ = mean(|x|) / sqrt(2/π)
        sigma_ = static_cast<float>(sum_abs / static_cast<double>(n_components)) /
                 std::sqrt(2.0f / std::numbers::pi_v<float>);

        // --- Collect |signDist - δ_true| with probe tau=0.5 ---
        tau_ = 0.5f;

        std::vector<std::pair<int, int>> pairs(static_cast<size_t>(n_sample_pairs));
        for (int s = 0; s < n_sample_pairs; ++s) {
            int i = pick(rng);
            int j = pick(rng);
            if (i == j) j = (j + 1) % static_cast<int>(vecs.size());
            pairs[static_cast<size_t>(s)] = {i, j};
        }

        std::vector<float> errors(static_cast<size_t>(n_sample_pairs));
#ifdef _OPENMP
#pragma omp parallel if (n_sample_pairs >= 512)
#endif
        {
            std::vector<uint64_t> bqP(static_cast<size_t>(words_) * 2);
            std::vector<uint64_t> bqQ(static_cast<size_t>(words_) * 2);
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int s = 0; s < n_sample_pairs; ++s) {
                const int i = pairs[static_cast<size_t>(s)].first;
                const int j = pairs[static_cast<size_t>(s)].second;
                encode(vecs[i], bqP.data());
                encode(vecs[j], bqQ.data());
                const float delta_bq = signDist(bqP.data(), bqQ.data(), words_, dim_);
                const float delta_true = computeNormalizedDistance(vecs[i], vecs[j], dim_, metric);
                errors[static_cast<size_t>(s)] = std::abs(delta_bq - delta_true);
            }
        }

        // tau = 99th percentile of error distribution
        int p99_idx = static_cast<int>(static_cast<float>(errors.size()) * 0.99f);
        p99_idx = std::min(p99_idx, static_cast<int>(errors.size()) - 1);
        std::nth_element(errors.begin(), errors.begin() + p99_idx, errors.end());
        tau_ = errors[p99_idx];
    }

    void serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&dim_), sizeof(dim_));
        os.write(reinterpret_cast<const char*>(&tau_), sizeof(tau_));
        os.write(reinterpret_cast<const char*>(&sigma_), sizeof(sigma_));
        uint32_t rot_size = static_cast<uint32_t>(rotation_.size());
        os.write(reinterpret_cast<const char*>(&rot_size), sizeof(rot_size));
        if (rot_size > 0) os.write(reinterpret_cast<const char*>(rotation_.data()), rot_size * sizeof(float));
    }

    void deserialize(std::istream& is) {
        auto reset_invalid = [&](const char* msg) {
            rotation_.clear();
            dim_ = 0;
            words_ = 0;
            tau_ = 0.0f;
            sigma_ = 1.0f;
            throw std::runtime_error(msg);
        };
        is.read(reinterpret_cast<char*>(&dim_), sizeof(dim_));
        is.read(reinterpret_cast<char*>(&tau_), sizeof(tau_));
        is.read(reinterpret_cast<char*>(&sigma_), sizeof(sigma_));
        if (!is || dim_ <= 0 || dim_ > 65535) {
            reset_invalid("SignQuantizer::deserialize: invalid header or stream error");
        }
        words_ = (dim_ + 63) / 64;
        uint32_t rot_size = 0;
        is.read(reinterpret_cast<char*>(&rot_size), sizeof(rot_size));
        const uint64_t expected_rot = static_cast<uint64_t>(dim_) * static_cast<uint64_t>(dim_);
        if (!is || static_cast<uint64_t>(rot_size) != expected_rot) {
            reset_invalid("SignQuantizer::deserialize: invalid rotation size or stream error");
        }
        const uint64_t rot_bytes = static_cast<uint64_t>(rot_size) * sizeof(float);
        if (!io::check_remaining_bytes(is, rot_bytes)) {
            reset_invalid("SignQuantizer::deserialize: stream truncated before rotation payload");
        }
        rotation_.resize(rot_size);
        if (!io::read_span(is, rotation_.data(), rot_size)) {
            reset_invalid("SignQuantizer::deserialize: stream error");
        }
    }

private:
    int dim_;
    int words_;
    float tau_;
    float sigma_;
    std::vector<float> rotation_; // Row-major rotation matrix [dim_ × dim_]

    // L2-normalize `raw` to unit length, then apply the rotation matrix.
    // out_rotated[i] = Σⱼ rotation_[i*dim_+j] * (raw[j] / ||raw||₂).
    // The 1e-12 epsilon in the norm prevents division by zero for zero vectors.
    void applyNormalizeAndRotate(const float* raw, float* out_rotated) const {
        assert(!rotation_.empty() && "rotation not initialized; call setRotation or setIdentityRotation first");
        thread_local std::vector<float> normalized;
        normalized.resize(dim_);
        const float inv_n = 1.0f / std::sqrt(norm_sq_f32(raw, dim_) + 1e-12f);
#if defined(__AVX512F__)
        {
            __m512 vinv = _mm512_set1_ps(inv_n);
            int i = 0;
            for (; i + 16 <= dim_; i += 16)
                _mm512_storeu_ps(normalized.data() + i, _mm512_mul_ps(_mm512_loadu_ps(raw + i), vinv));
            {
                __m256 vi8 = _mm256_set1_ps(inv_n);
                for (; i + 8 <= dim_; i += 8)
                    _mm256_storeu_ps(normalized.data() + i, _mm256_mul_ps(_mm256_loadu_ps(raw + i), vi8));
            }
            {
                __m128 vi4 = _mm_set1_ps(inv_n);
                for (; i + 4 <= dim_; i += 4)
                    _mm_storeu_ps(normalized.data() + i, _mm_mul_ps(_mm_loadu_ps(raw + i), vi4));
            }
            for (; i < dim_; ++i) normalized[i] = raw[i] * inv_n;
        }
        {
            const float* nptr = normalized.data();
            const float* rot = rotation_.data();
            int r = 0;
            for (; r + 4 <= dim_; r += 4) {
                const float* r0 = rot + static_cast<size_t>(r + 0) * dim_;
                const float* r1 = rot + static_cast<size_t>(r + 1) * dim_;
                const float* r2 = rot + static_cast<size_t>(r + 2) * dim_;
                const float* r3 = rot + static_cast<size_t>(r + 3) * dim_;
                __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(),
                       s3 = _mm512_setzero_ps();
                int j = 0;
                for (; j + 16 <= dim_; j += 16) {
                    const __m512 nv = _mm512_loadu_ps(nptr + j);
                    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(r0 + j), nv, s0);
                    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + j), nv, s1);
                    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + j), nv, s2);
                    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + j), nv, s3);
                }
                float a0 = _mm512_reduce_add_ps(s0), a1 = _mm512_reduce_add_ps(s1), a2 = _mm512_reduce_add_ps(s2),
                      a3 = _mm512_reduce_add_ps(s3);
                for (; j < dim_; ++j) {
                    const float nv = nptr[j];
                    a0 += r0[j] * nv;
                    a1 += r1[j] * nv;
                    a2 += r2[j] * nv;
                    a3 += r3[j] * nv;
                }
                out_rotated[r + 0] = a0;
                out_rotated[r + 1] = a1;
                out_rotated[r + 2] = a2;
                out_rotated[r + 3] = a3;
            }
            for (; r < dim_; ++r) {
                out_rotated[r] = ip_f32(rot + static_cast<size_t>(r) * dim_, nptr, dim_);
            }
        }
#elif defined(__AVX__)
        {
            __m256 vinv = _mm256_set1_ps(inv_n);
            int i = 0;
            for (; i + 8 <= dim_; i += 8)
                _mm256_storeu_ps(normalized.data() + i, _mm256_mul_ps(_mm256_loadu_ps(raw + i), vinv));
            {
                __m128 vi4 = _mm_set1_ps(inv_n);
                for (; i + 4 <= dim_; i += 4)
                    _mm_storeu_ps(normalized.data() + i, _mm_mul_ps(_mm_loadu_ps(raw + i), vi4));
            }
            for (; i < dim_; ++i) normalized[i] = raw[i] * inv_n;
        }
        {
            const float* nptr = normalized.data();
            const float* rot = rotation_.data();
            int r = 0;
            for (; r + 4 <= dim_; r += 4) {
                const float* r0 = rot + static_cast<size_t>(r + 0) * dim_;
                const float* r1 = rot + static_cast<size_t>(r + 1) * dim_;
                const float* r2 = rot + static_cast<size_t>(r + 2) * dim_;
                const float* r3 = rot + static_cast<size_t>(r + 3) * dim_;
                __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(),
                       s3 = _mm256_setzero_ps();
                int j = 0;
                for (; j + 8 <= dim_; j += 8) {
                    const __m256 nv = _mm256_loadu_ps(nptr + j);
                    s0 = af_fmadd256(_mm256_loadu_ps(r0 + j), nv, s0);
                    s1 = af_fmadd256(_mm256_loadu_ps(r1 + j), nv, s1);
                    s2 = af_fmadd256(_mm256_loadu_ps(r2 + j), nv, s2);
                    s3 = af_fmadd256(_mm256_loadu_ps(r3 + j), nv, s3);
                }
                float out4[4];
                hsum4_ps_avx2(s0, s1, s2, s3, out4);
                for (; j < dim_; ++j) {
                    const float nv = nptr[j];
                    out4[0] += r0[j] * nv;
                    out4[1] += r1[j] * nv;
                    out4[2] += r2[j] * nv;
                    out4[3] += r3[j] * nv;
                }
                out_rotated[r + 0] = out4[0];
                out_rotated[r + 1] = out4[1];
                out_rotated[r + 2] = out4[2];
                out_rotated[r + 3] = out4[3];
            }
            for (; r < dim_; ++r) {
                out_rotated[r] = ip_f32(rot + static_cast<size_t>(r) * dim_, nptr, dim_);
            }
        }
#else
        for (int i = 0; i < dim_; i++) normalized[i] = raw[i] * inv_n;
        for (int i = 0; i < dim_; i++) {
            out_rotated[i] = ip_f32(rotation_.data() + static_cast<size_t>(i) * dim_, normalized.data(), dim_);
        }
#endif
    }

    static float computeNormalizedDistance(const float* p, const float* q, int D, ArcFlare::MetricType metric) {
        const float np = std::sqrt(norm_sq_f32(p, D) + 1e-12f);
        const float nq = std::sqrt(norm_sq_f32(q, D) + 1e-12f);

        if (metric == ArcFlare::MetricType::InnerProduct) {
            float dot = ip_f32(p, q, D) / (np * nq);
            dot = std::max(-1.0f, std::min(1.0f, dot));
            return (1.0f - dot) / 2.0f;
        } else {
            float dist2 = 0.0f;
#if defined(__AVX512F__)
            {
                __m512 vip = _mm512_set1_ps(1.f / np), viq = _mm512_set1_ps(1.f / nq);
                __m512 ad = _mm512_setzero_ps();
                int i = 0;
                for (; i + 16 <= D; i += 16) {
                    __m512 d = _mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps(p + i), vip),
                                             _mm512_mul_ps(_mm512_loadu_ps(q + i), viq));
                    ad = _mm512_fmadd_ps(d, d, ad);
                }
                dist2 = _mm512_reduce_add_ps(ad);
#if defined(__FMA__)
                {
                    __m256 vip8 = _mm256_set1_ps(1.f / np), viq8 = _mm256_set1_ps(1.f / nq);
                    __m256 t8 = _mm256_setzero_ps();
                    for (; i + 8 <= D; i += 8) {
                        __m256 d = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(p + i), vip8),
                                                 _mm256_mul_ps(_mm256_loadu_ps(q + i), viq8));
                        t8 = _mm256_fmadd_ps(d, d, t8);
                    }
                    dist2 += hsum_ps_avx2(t8);
                }
                {
                    __m128 vip4 = _mm_set1_ps(1.f / np), viq4 = _mm_set1_ps(1.f / nq);
                    __m128 t4 = _mm_setzero_ps();
                    for (; i + 4 <= D; i += 4) {
                        __m128 d =
                            _mm_sub_ps(_mm_mul_ps(_mm_loadu_ps(p + i), vip4), _mm_mul_ps(_mm_loadu_ps(q + i), viq4));
                        t4 = _mm_fmadd_ps(d, d, t4);
                    }
                    dist2 += hsum_ps_sse(t4);
                }
#endif
                for (; i < D; ++i) {
                    float d = p[i] / np - q[i] / nq;
                    dist2 += d * d;
                }
            }
#elif defined(__AVX__)
            {
                __m256 vip = _mm256_set1_ps(1.f / np), viq = _mm256_set1_ps(1.f / nq);
                __m256 ad = _mm256_setzero_ps();
                int i = 0;
                for (; i + 8 <= D; i += 8) {
                    __m256 d = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(p + i), vip),
                                             _mm256_mul_ps(_mm256_loadu_ps(q + i), viq));
                    ad = af_fmadd256(d, d, ad);
                }
                dist2 = hsum_ps_avx2(ad);
                {
                    __m128 vip4 = _mm_set1_ps(1.f / np), viq4 = _mm_set1_ps(1.f / nq);
                    __m128 t4 = _mm_setzero_ps();
                    for (; i + 4 <= D; i += 4) {
                        __m128 d =
                            _mm_sub_ps(_mm_mul_ps(_mm_loadu_ps(p + i), vip4), _mm_mul_ps(_mm_loadu_ps(q + i), viq4));
                        t4 = af_fmadd128(d, d, t4);
                    }
                    dist2 += hsum_ps_sse(t4);
                }
                for (; i < D; ++i) {
                    float d = p[i] / np - q[i] / nq;
                    dist2 += d * d;
                }
            }
#else
            for (int i = 0; i < D; i++) {
                float d = p[i] / np - q[i] / nq;
                dist2 += d * d;
            }
#endif
            return dist2 / 4.0f;
        }
    }
};

} // namespace ArcFlare
