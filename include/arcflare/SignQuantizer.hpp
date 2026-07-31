// include/arcflare/SignQuantizer.h
// SignQuantizer: PCA rotation + 2-bit sign/magnitude encoding + tau calibration.
//
// Pipeline: L2-normalize input → multiply by rotation matrix → threshold at 0 (sign)
//           and tau_raw = tau_normalized * sigma (magnitude).
//
// Plane A (sign):      bit i = 1 iff rotated[i] < 0
// Plane B (magnitude): bit i = 1 iff |rotated[i]| > tau_raw
#pragma once

#if defined(__AVX512F__) || defined(__AVX2__)
#  include <immintrin.h>
#endif

#include "arcflare/SignDistance.hpp"
#include "arcflare/MetricType.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <random>
#include <vector>

namespace ArcFlare {

class SignQuantizer {
 public:
  SignQuantizer() : dim_(0), words_(0), tau_(0.0f), sigma_(1.0f), rotation_dim_(0) {}

  // Initialize for the given dimension. Must call before any other method.
  // dim must be a positive multiple of 64.
  void init(int dim) {
    assert(dim > 0 && "Dimension must be positive");
    dim_          = dim;
    words_        = (dim + 63) / 64;  // ceil to cover all bits
    tau_          = 0.0f;
    sigma_        = 1.0f;
    rotation_dim_ = 0;
    rotation_.clear();
  }

  // Use identity rotation (no rotation). Useful for testing.
  // WARNING: do NOT use with non-negative input vectors (e.g. SIFT histograms).
  // All sign bits will be 0, making sign distance always 0.
  void setIdentityRotation() {
    rotation_dim_ = dim_;
    rotation_.assign(static_cast<size_t>(dim_) * dim_, 0.0f);
    for (int i = 0; i < dim_; i++) rotation_[i * dim_ + i] = 1.0f;
  }

  // Random orthogonal rotation via Gram-Schmidt on a random Gaussian matrix.
  // Mixes all dimensions, making sign bits informative even for non-negative
  // inputs (e.g. SIFT histograms after L2 normalization).
  // O(D³) to generate (once at index build time), O(D²) to apply per encode.
  void setRandomRotation(uint32_t seed = 42) {
    rotation_dim_ = dim_;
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
      float* ri = rotation_.data() + i * D;
      std::copy(M.begin() + i * D, M.begin() + (i + 1) * D, ri);
      // Subtract projections onto already-orthogonalized rows
      for (int j = 0; j < i; ++j) {
        const float* rj = rotation_.data() + j * D;
        float dot = 0.0f;
#if defined(__AVX512F__)
        { __m512 a=_mm512_setzero_ps(); int k=0;
          for (; k+16<=D; k+=16) a=_mm512_fmadd_ps(_mm512_loadu_ps(rj+k),_mm512_loadu_ps(ri+k),a);
          dot=_mm512_reduce_add_ps(a);
          { __m256 t8=_mm256_setzero_ps();
            for (; k+8<=D; k+=8) t8=_mm256_fmadd_ps(_mm256_loadu_ps(rj+k),_mm256_loadu_ps(ri+k),t8);
            __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
            __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
            dot+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
          { __m128 t4=_mm_setzero_ps();
            for (; k+4<=D; k+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(rj+k),_mm_loadu_ps(ri+k),t4);
            t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
            dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
          for (; k<D; ++k) dot+=rj[k]*ri[k]; }
        { __m512 vd=_mm512_set1_ps(dot); int k=0;
          for (; k+16<=D; k+=16)
            _mm512_storeu_ps(ri+k,_mm512_fnmadd_ps(vd,_mm512_loadu_ps(rj+k),_mm512_loadu_ps(ri+k)));
          { __m256 vd8=_mm256_set1_ps(dot);
            for (; k+8<=D; k+=8)
              _mm256_storeu_ps(ri+k,_mm256_fnmadd_ps(vd8,_mm256_loadu_ps(rj+k),_mm256_loadu_ps(ri+k))); }
          { __m128 vd4=_mm_set1_ps(dot);
            for (; k+4<=D; k+=4)
              _mm_storeu_ps(ri+k,_mm_fnmadd_ps(vd4,_mm_loadu_ps(rj+k),_mm_loadu_ps(ri+k))); }
          for (; k<D; ++k) ri[k]-=dot*rj[k]; }
#elif defined(__AVX2__) && defined(__FMA__)
        { __m256 a=_mm256_setzero_ps(); int k=0;
          for (; k+8<=D; k+=8) a=_mm256_fmadd_ps(_mm256_loadu_ps(rj+k),_mm256_loadu_ps(ri+k),a);
          __m128 lo=_mm256_castps256_ps128(a),hi=_mm256_extractf128_ps(a,1);
          __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
          sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); dot=_mm_cvtss_f32(sv);
          { __m128 t4=_mm_setzero_ps();
            for (; k+4<=D; k+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(rj+k),_mm_loadu_ps(ri+k),t4);
            t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
            dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
          for (; k<D; ++k) dot+=rj[k]*ri[k]; }
        { __m256 vd=_mm256_set1_ps(dot); int k=0;
          for (; k+8<=D; k+=8)
            _mm256_storeu_ps(ri+k,_mm256_fnmadd_ps(vd,_mm256_loadu_ps(rj+k),_mm256_loadu_ps(ri+k)));
          { __m128 vd4=_mm_set1_ps(dot);
            for (; k+4<=D; k+=4)
              _mm_storeu_ps(ri+k,_mm_fnmadd_ps(vd4,_mm_loadu_ps(rj+k),_mm_loadu_ps(ri+k))); }
          for (; k<D; ++k) ri[k]-=dot*rj[k]; }
#else
        for (int k = 0; k < D; ++k) dot += rj[k] * ri[k];
        for (int k = 0; k < D; ++k) ri[k] -= dot * rj[k];
#endif
      }
      // Normalize row i
      float norm2 = 0.0f;
#if defined(__AVX512F__)
      { __m512 a=_mm512_setzero_ps(); int k=0;
        for (; k+16<=D; k+=16) a=_mm512_fmadd_ps(_mm512_loadu_ps(ri+k),_mm512_loadu_ps(ri+k),a);
        norm2=_mm512_reduce_add_ps(a);
        { __m256 t8=_mm256_setzero_ps();
          for (; k+8<=D; k+=8)
            { __m256 x=_mm256_loadu_ps(ri+k); t8=_mm256_fmadd_ps(x,x,t8); }
          __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
          __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
          norm2+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
        { __m128 t4=_mm_setzero_ps();
          for (; k+4<=D; k+=4)
            { __m128 x=_mm_loadu_ps(ri+k); t4=_mm_fmadd_ps(x,x,t4); }
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          norm2+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; k<D; ++k) norm2+=ri[k]*ri[k]; }
#elif defined(__AVX2__) && defined(__FMA__)
      { __m256 a=_mm256_setzero_ps(); int k=0;
        for (; k+8<=D; k+=8) a=_mm256_fmadd_ps(_mm256_loadu_ps(ri+k),_mm256_loadu_ps(ri+k),a);
        __m128 lo=_mm256_castps256_ps128(a),hi=_mm256_extractf128_ps(a,1);
        __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
        sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); norm2=_mm_cvtss_f32(sv);
        { __m128 t4=_mm_setzero_ps();
          for (; k+4<=D; k+=4)
            { __m128 x=_mm_loadu_ps(ri+k); t4=_mm_fmadd_ps(x,x,t4); }
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          norm2+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; k<D; ++k) norm2+=ri[k]*ri[k]; }
#else
      for (int k = 0; k < D; ++k) norm2 += ri[k] * ri[k];
#endif
      if (norm2 > 1e-12f) {
        float inv = 1.0f / std::sqrt(norm2);
#if defined(__AVX512F__)
        { __m512 vinv=_mm512_set1_ps(inv); int k=0;
          for (; k+16<=D; k+=16) _mm512_storeu_ps(ri+k,_mm512_mul_ps(_mm512_loadu_ps(ri+k),vinv));
          { __m256 vi8=_mm256_set1_ps(inv);
            for (; k+8<=D; k+=8) _mm256_storeu_ps(ri+k,_mm256_mul_ps(_mm256_loadu_ps(ri+k),vi8)); }
          { __m128 vi4=_mm_set1_ps(inv);
            for (; k+4<=D; k+=4) _mm_storeu_ps(ri+k,_mm_mul_ps(_mm_loadu_ps(ri+k),vi4)); }
          for (; k<D; ++k) ri[k]*=inv; }
#elif defined(__AVX2__)
        { __m256 vinv=_mm256_set1_ps(inv); int k=0;
          for (; k+8<=D; k+=8) _mm256_storeu_ps(ri+k,_mm256_mul_ps(_mm256_loadu_ps(ri+k),vinv));
          { __m128 vi4=_mm_set1_ps(inv);
            for (; k+4<=D; k+=4) _mm_storeu_ps(ri+k,_mm_mul_ps(_mm_loadu_ps(ri+k),vi4)); }
          for (; k<D; ++k) ri[k]*=inv; }
#else
        for (int k = 0; k < D; ++k) ri[k] *= inv;
#endif
      }
    }
  }

  void setTau(float tau_normalized) { tau_ = tau_normalized; }
  void setSigma(float sigma)        { sigma_ = sigma; }

  int   dim()   const { return dim_; }
  int   words() const { return words_; }
  float tau()   const { return tau_; }
  float sigma() const { return sigma_; }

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
    // dim_ is a multiple of 64 (⇒ multiple of 16).
    // _mm512_cmp_ps_mask extracts 16 comparison results as a __mmask16 in one instruction.
    // 4 masks × 16 bits = 64 bits fills each uint64 word pair exactly.
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vtau  = _mm512_set1_ps(tau_raw);
    for (int i = 0; i < dim_; i += 16) {
        __m512    v  = _mm512_loadu_ps(rotated.data() + i);
        __mmask16 sm = _mm512_cmp_ps_mask(v, vzero, _CMP_LT_OS);              // v < 0
        __mmask16 mm = _mm512_cmp_ps_mask(_mm512_abs_ps(v), vtau, _CMP_GT_OS); // |v| > tau
        int word = i / 64, bit = i % 64;
        out_bq[word * 2]     |= (uint64_t)(uint16_t)sm << bit;
        out_bq[word * 2 + 1] |= (uint64_t)(uint16_t)mm << bit;
    }
#else
    for (int i = 0; i < dim_; i++) {
      float x = rotated[i];
      if (x < 0.0f)
        out_bq[i / 64 * 2]     |= (uint64_t(1) << (i % 64));  // sign word
      if (std::abs(x) > tau_raw)
        out_bq[i / 64 * 2 + 1] |= (uint64_t(1) << (i % 64));  // mag word
    }
#endif
  }

  // Calibrate tau empirically from a sample of vector pairs.
  // metric: MetricType::InnerProduct (cosine) or MetricType::L2.
  // Sets sigma_ from component distribution, then tau_ to 99th-percentile of
  // |signDist - δ_true| errors measured with an initial tau=0.5 probe.
  void calibrateTau(
      const std::vector<const float*>& vecs,
      int n_sample_pairs,
      ArcFlare::MetricType metric) {
    if (static_cast<int>(vecs.size()) < 2 || n_sample_pairs <= 0) return;
    // Pair count in 64-bit: n*(n-1)/2 overflows int32 for n >= 46342, which is
    // signed-overflow UB — GCC codegen yields a negative count and a huge
    // errors.reserve() → std::bad_alloc for any calibration sample >= 50k.
    const int64_t max_pairs = static_cast<int64_t>(vecs.size()) *
                              (static_cast<int64_t>(vecs.size()) - 1) / 2;
    if (static_cast<int64_t>(n_sample_pairs) > max_pairs)
        n_sample_pairs = static_cast<int>(max_pairs);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> pick(0, static_cast<int>(vecs.size()) - 1);

    // --- Estimate sigma from sample of rotated components ---
    thread_local std::vector<float> rotated_buf;
    rotated_buf.resize(dim_);

    int n_vecs_sample = std::min(1000, static_cast<int>(vecs.size()));
    std::vector<float> all_abs_components;
    all_abs_components.reserve(static_cast<size_t>(n_vecs_sample) * dim_);
    for (int s = 0; s < n_vecs_sample; s++) {
      int idx = pick(rng);
      applyNormalizeAndRotate(vecs[idx], rotated_buf.data());
      for (int i = 0; i < dim_; i++)
        all_abs_components.push_back(std::abs(rotated_buf[i]));
    }
    float sum_abs = 0.0f;
    for (float v : all_abs_components) sum_abs += v;
    // E[|N(0,σ²)|] = σ·sqrt(2/π)  →  σ = mean(|x|) / sqrt(2/π)
    sigma_ = (sum_abs / static_cast<float>(all_abs_components.size()))
             / std::sqrt(2.0f / static_cast<float>(M_PI));

    // --- Collect |signDist - δ_true| with probe tau=0.5 ---
    tau_ = 0.5f;

    std::vector<float> errors;
    errors.reserve(n_sample_pairs);

    std::vector<uint64_t> bqP(static_cast<size_t>(words_) * 2);
    std::vector<uint64_t> bqQ(static_cast<size_t>(words_) * 2);

    for (int s = 0; s < n_sample_pairs; s++) {
      int i = pick(rng);
      int j = pick(rng);
      if (i == j) j = (j + 1) % static_cast<int>(vecs.size());

      encode(vecs[i], bqP.data());
      encode(vecs[j], bqQ.data());

      float delta_bq   = signDist(bqP.data(), bqQ.data(), words_, dim_);
      float delta_true = computeNormalizedDistance(vecs[i], vecs[j], dim_, metric);

      errors.push_back(std::abs(delta_bq - delta_true));
    }

    // tau = 99th percentile of error distribution
    std::sort(errors.begin(), errors.end());
    int p99_idx = static_cast<int>(static_cast<float>(errors.size()) * 0.99f);
    p99_idx = std::min(p99_idx, static_cast<int>(errors.size()) - 1);
    tau_ = errors[p99_idx];
  }

  void serialize(std::ostream& os) const {
    os.write(reinterpret_cast<const char*>(&dim_),   sizeof(dim_));
    os.write(reinterpret_cast<const char*>(&tau_),   sizeof(tau_));
    os.write(reinterpret_cast<const char*>(&sigma_), sizeof(sigma_));
    uint32_t rot_size = static_cast<uint32_t>(rotation_.size());
    os.write(reinterpret_cast<const char*>(&rot_size), sizeof(rot_size));
    if (rot_size > 0)
      os.write(reinterpret_cast<const char*>(rotation_.data()), rot_size * sizeof(float));
  }

  void deserialize(std::istream& is) {
    is.read(reinterpret_cast<char*>(&dim_),   sizeof(dim_));
    is.read(reinterpret_cast<char*>(&tau_),   sizeof(tau_));
    is.read(reinterpret_cast<char*>(&sigma_), sizeof(sigma_));
    if (!is) throw std::runtime_error("SignQuantizer::deserialize: stream error");
    words_ = dim_ / 64;
    uint32_t rot_size = 0;
    is.read(reinterpret_cast<char*>(&rot_size), sizeof(rot_size));
    rotation_.resize(rot_size);
    if (rot_size > 0)
      is.read(reinterpret_cast<char*>(rotation_.data()), rot_size * sizeof(float));
    if (!is) {
      rotation_.clear();
      dim_ = 0; words_ = 0; tau_ = 0.0f; sigma_ = 1.0f; rotation_dim_ = 0;
      throw std::runtime_error("SignQuantizer::deserialize: stream error");
    }
    rotation_dim_ = dim_;
  }

 private:
  int   dim_;
  int   words_;
  float tau_;
  float sigma_;
  int   rotation_dim_;
  std::vector<float> rotation_;  // Row-major rotation matrix [dim_ × dim_]

  // L2-normalize `raw` to unit length, then apply the rotation matrix.
  // out_rotated[i] = Σⱼ rotation_[i*dim_+j] * (raw[j] / ||raw||₂).
  // The 1e-12 epsilon in the norm prevents division by zero for zero vectors.
  void applyNormalizeAndRotate(const float* raw, float* out_rotated) const {
    assert(!rotation_.empty() && "rotation not initialized; call setRotation or setIdentityRotation first");
    thread_local std::vector<float> normalized;
    normalized.resize(dim_);
#if defined(__AVX512F__)
    {
      __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps(),
             a2=_mm512_setzero_ps(), a3=_mm512_setzero_ps();
      int i = 0;
      for (; i + 64 <= dim_; i += 64) {
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(raw+i+ 0),_mm512_loadu_ps(raw+i+ 0),a0);
        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(raw+i+16),_mm512_loadu_ps(raw+i+16),a1);
        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(raw+i+32),_mm512_loadu_ps(raw+i+32),a2);
        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(raw+i+48),_mm512_loadu_ps(raw+i+48),a3);
      }
      a0 = _mm512_add_ps(a0,a1); a2 = _mm512_add_ps(a2,a3); a0 = _mm512_add_ps(a0,a2);
      for (; i + 16 <= dim_; i += 16)
        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(raw+i),_mm512_loadu_ps(raw+i),a0);
      float ns = _mm512_reduce_add_ps(a0);
      { __m256 t8=_mm256_setzero_ps();
        for (; i+8<=dim_; i+=8)
          { __m256 x=_mm256_loadu_ps(raw+i); t8=_mm256_fmadd_ps(x,x,t8); }
        __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
        __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
        ns+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
      { __m128 t4=_mm_setzero_ps();
        for (; i+4<=dim_; i+=4)
          { __m128 x=_mm_loadu_ps(raw+i); t4=_mm_fmadd_ps(x,x,t4); }
        t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
        ns+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
      for (; i < dim_; ++i) ns += raw[i]*raw[i];
      const float inv_n = 1.f / std::sqrt(ns + 1e-12f);
      __m512 vinv = _mm512_set1_ps(inv_n);
      i = 0;
      for (; i + 16 <= dim_; i += 16)
        _mm512_storeu_ps(normalized.data()+i, _mm512_mul_ps(_mm512_loadu_ps(raw+i), vinv));
      { __m256 vi8=_mm256_set1_ps(inv_n);
        for (; i+8<=dim_; i+=8)
          _mm256_storeu_ps(normalized.data()+i,_mm256_mul_ps(_mm256_loadu_ps(raw+i),vi8)); }
      { __m128 vi4=_mm_set1_ps(inv_n);
        for (; i+4<=dim_; i+=4)
          _mm_storeu_ps(normalized.data()+i,_mm_mul_ps(_mm_loadu_ps(raw+i),vi4)); }
      for (; i < dim_; ++i) normalized[i] = raw[i] * inv_n;
    }
    {
      const float* nptr = normalized.data();
      const float* rot  = rotation_.data();
      for (int r = 0; r < dim_; ++r) {
        const float* row = rot + r * dim_;
        __m512 s0=_mm512_setzero_ps(), s1=_mm512_setzero_ps(),
               s2=_mm512_setzero_ps(), s3=_mm512_setzero_ps();
        int j = 0;
        for (; j + 64 <= dim_; j += 64) {
          s0 = _mm512_fmadd_ps(_mm512_loadu_ps(row+j+ 0),_mm512_loadu_ps(nptr+j+ 0),s0);
          s1 = _mm512_fmadd_ps(_mm512_loadu_ps(row+j+16),_mm512_loadu_ps(nptr+j+16),s1);
          s2 = _mm512_fmadd_ps(_mm512_loadu_ps(row+j+32),_mm512_loadu_ps(nptr+j+32),s2);
          s3 = _mm512_fmadd_ps(_mm512_loadu_ps(row+j+48),_mm512_loadu_ps(nptr+j+48),s3);
        }
        s0 = _mm512_add_ps(s0,s1); s2 = _mm512_add_ps(s2,s3); s0 = _mm512_add_ps(s0,s2);
        for (; j + 16 <= dim_; j += 16)
          s0 = _mm512_fmadd_ps(_mm512_loadu_ps(row+j),_mm512_loadu_ps(nptr+j),s0);
        float s = _mm512_reduce_add_ps(s0);
        { __m256 t8=_mm256_setzero_ps();
          for (; j+8<=dim_; j+=8) t8=_mm256_fmadd_ps(_mm256_loadu_ps(row+j),_mm256_loadu_ps(nptr+j),t8);
          __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
          __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
          s+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
        { __m128 t4=_mm_setzero_ps();
          for (; j+4<=dim_; j+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(row+j),_mm_loadu_ps(nptr+j),t4);
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          s+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; j < dim_; ++j) s += row[j] * nptr[j];
        out_rotated[r] = s;
      }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    {
      __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
      int i = 0;
      for (; i + 16 <= dim_; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(raw+i  ),_mm256_loadu_ps(raw+i  ),a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(raw+i+8),_mm256_loadu_ps(raw+i+8),a1);
      }
      a0 = _mm256_add_ps(a0,a1);
      for (; i + 8 <= dim_; i += 8)
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(raw+i),_mm256_loadu_ps(raw+i),a0);
      __m128 lo=_mm256_castps256_ps128(a0), hi=_mm256_extractf128_ps(a0,1);
      __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
      sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); float ns=_mm_cvtss_f32(sv);
      { __m128 t4=_mm_setzero_ps();
        for (; i+4<=dim_; i+=4)
          { __m128 x=_mm_loadu_ps(raw+i); t4=_mm_fmadd_ps(x,x,t4); }
        t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
        ns+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
      for (; i < dim_; ++i) ns += raw[i]*raw[i];
      const float inv_n = 1.f / std::sqrt(ns + 1e-12f);
      __m256 vinv = _mm256_set1_ps(inv_n);
      i = 0;
      for (; i + 8 <= dim_; i += 8)
        _mm256_storeu_ps(normalized.data()+i, _mm256_mul_ps(_mm256_loadu_ps(raw+i), vinv));
      { __m128 vi4=_mm_set1_ps(inv_n);
        for (; i+4<=dim_; i+=4)
          _mm_storeu_ps(normalized.data()+i,_mm_mul_ps(_mm_loadu_ps(raw+i),vi4)); }
      for (; i < dim_; ++i) normalized[i] = raw[i] * inv_n;
    }
    {
      const float* nptr = normalized.data();
      const float* rot  = rotation_.data();
      for (int r = 0; r < dim_; ++r) {
        const float* row = rot + r * dim_;
        __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps();
        int j = 0;
        for (; j + 16 <= dim_; j += 16) {
          s0 = _mm256_fmadd_ps(_mm256_loadu_ps(row+j  ),_mm256_loadu_ps(nptr+j  ),s0);
          s1 = _mm256_fmadd_ps(_mm256_loadu_ps(row+j+8),_mm256_loadu_ps(nptr+j+8),s1);
        }
        s0 = _mm256_add_ps(s0,s1);
        for (; j + 8 <= dim_; j += 8)
          s0 = _mm256_fmadd_ps(_mm256_loadu_ps(row+j),_mm256_loadu_ps(nptr+j),s0);
        __m128 lo=_mm256_castps256_ps128(s0), hi=_mm256_extractf128_ps(s0,1);
        __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
        sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1));
        float s=_mm_cvtss_f32(sv);
        { __m128 t4=_mm_setzero_ps();
          for (; j+4<=dim_; j+=4) t4=_mm_fmadd_ps(_mm_loadu_ps(row+j),_mm_loadu_ps(nptr+j),t4);
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          s+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; j < dim_; ++j) s += row[j] * nptr[j];
        out_rotated[r] = s;
      }
    }
#else
    float norm = 0.0f;
    for (int i = 0; i < dim_; i++) norm += raw[i] * raw[i];
    norm = std::sqrt(norm + 1e-12f);
    for (int i = 0; i < dim_; i++) normalized[i] = raw[i] / norm;
    for (int i = 0; i < dim_; i++) {
      float s = 0.0f;
      const float* row = rotation_.data() + i * dim_;
      for (int j = 0; j < dim_; j++) s += row[j] * normalized[j];
      out_rotated[i] = s;
    }
#endif
  }

  static float computeNormalizedDistance(
      const float* p, const float* q, int D,
      ArcFlare::MetricType metric) {
    float np = 0.0f, nq = 0.0f;
#if defined(__AVX512F__)
    { __m512 ap=_mm512_setzero_ps(), aq=_mm512_setzero_ps(); int i=0;
      for (; i+16<=D; i+=16) {
        ap=_mm512_fmadd_ps(_mm512_loadu_ps(p+i),_mm512_loadu_ps(p+i),ap);
        aq=_mm512_fmadd_ps(_mm512_loadu_ps(q+i),_mm512_loadu_ps(q+i),aq);
      }
      np=_mm512_reduce_add_ps(ap); nq=_mm512_reduce_add_ps(aq);
      { __m256 t8p=_mm256_setzero_ps(), t8q=_mm256_setzero_ps();
        for (; i+8<=D; i+=8) {
          __m256 vp=_mm256_loadu_ps(p+i), vq=_mm256_loadu_ps(q+i);
          t8p=_mm256_fmadd_ps(vp,vp,t8p); t8q=_mm256_fmadd_ps(vq,vq,t8q); }
        __m128 lp=_mm256_castps256_ps128(t8p),hp=_mm256_extractf128_ps(t8p,1);
        __m128 lq=_mm256_castps256_ps128(t8q),hq=_mm256_extractf128_ps(t8q,1);
        __m128 rp=_mm_add_ps(lp,hp); rp=_mm_add_ps(rp,_mm_movehl_ps(rp,rp));
        np+=_mm_cvtss_f32(_mm_add_ss(rp,_mm_shuffle_ps(rp,rp,1)));
        __m128 rq=_mm_add_ps(lq,hq); rq=_mm_add_ps(rq,_mm_movehl_ps(rq,rq));
        nq+=_mm_cvtss_f32(_mm_add_ss(rq,_mm_shuffle_ps(rq,rq,1))); }
      { __m128 t4p=_mm_setzero_ps(), t4q=_mm_setzero_ps();
        for (; i+4<=D; i+=4) {
          __m128 vp=_mm_loadu_ps(p+i), vq=_mm_loadu_ps(q+i);
          t4p=_mm_fmadd_ps(vp,vp,t4p); t4q=_mm_fmadd_ps(vq,vq,t4q); }
        t4p=_mm_add_ps(t4p,_mm_movehl_ps(t4p,t4p));
        np+=_mm_cvtss_f32(_mm_add_ss(t4p,_mm_shuffle_ps(t4p,t4p,1)));
        t4q=_mm_add_ps(t4q,_mm_movehl_ps(t4q,t4q));
        nq+=_mm_cvtss_f32(_mm_add_ss(t4q,_mm_shuffle_ps(t4q,t4q,1))); }
      for (; i<D; ++i) { np+=p[i]*p[i]; nq+=q[i]*q[i]; } }
#elif defined(__AVX2__) && defined(__FMA__)
    { __m256 ap=_mm256_setzero_ps(), aq=_mm256_setzero_ps(); int i=0;
      for (; i+8<=D; i+=8) {
        ap=_mm256_fmadd_ps(_mm256_loadu_ps(p+i),_mm256_loadu_ps(p+i),ap);
        aq=_mm256_fmadd_ps(_mm256_loadu_ps(q+i),_mm256_loadu_ps(q+i),aq);
      }
      __m128 lp=_mm256_castps256_ps128(ap),hp=_mm256_extractf128_ps(ap,1);
      __m128 lq=_mm256_castps256_ps128(aq),hq=_mm256_extractf128_ps(aq,1);
      __m128 sp=_mm_add_ps(lp,hp); sp=_mm_add_ps(sp,_mm_movehl_ps(sp,sp));
      sp=_mm_add_ss(sp,_mm_shuffle_ps(sp,sp,1)); np=_mm_cvtss_f32(sp);
      __m128 sq=_mm_add_ps(lq,hq); sq=_mm_add_ps(sq,_mm_movehl_ps(sq,sq));
      sq=_mm_add_ss(sq,_mm_shuffle_ps(sq,sq,1)); nq=_mm_cvtss_f32(sq);
      { __m128 t4p=_mm_setzero_ps(), t4q=_mm_setzero_ps();
        for (; i+4<=D; i+=4) {
          __m128 vp=_mm_loadu_ps(p+i), vq=_mm_loadu_ps(q+i);
          t4p=_mm_fmadd_ps(vp,vp,t4p); t4q=_mm_fmadd_ps(vq,vq,t4q); }
        t4p=_mm_add_ps(t4p,_mm_movehl_ps(t4p,t4p));
        np+=_mm_cvtss_f32(_mm_add_ss(t4p,_mm_shuffle_ps(t4p,t4p,1)));
        t4q=_mm_add_ps(t4q,_mm_movehl_ps(t4q,t4q));
        nq+=_mm_cvtss_f32(_mm_add_ss(t4q,_mm_shuffle_ps(t4q,t4q,1))); }
      for (; i<D; ++i) { np+=p[i]*p[i]; nq+=q[i]*q[i]; } }
#else
    for (int i = 0; i < D; i++) { np += p[i] * p[i]; nq += q[i] * q[i]; }
#endif
    np = std::sqrt(np + 1e-12f);
    nq = std::sqrt(nq + 1e-12f);

    if (metric == ArcFlare::MetricType::InnerProduct) {
      float dot = 0.0f;
#if defined(__AVX512F__)
      { __m512 vip=_mm512_set1_ps(1.f/np), viq=_mm512_set1_ps(1.f/nq);
        __m512 ad=_mm512_setzero_ps(); int i=0;
        for (; i+16<=D; i+=16)
          ad=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_loadu_ps(p+i),vip),
                             _mm512_mul_ps(_mm512_loadu_ps(q+i),viq),ad);
        dot=_mm512_reduce_add_ps(ad);
        { __m256 vip8=_mm256_set1_ps(1.f/np), viq8=_mm256_set1_ps(1.f/nq);
          __m256 t8=_mm256_setzero_ps();
          for (; i+8<=D; i+=8)
            t8=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(p+i),vip8),
                               _mm256_mul_ps(_mm256_loadu_ps(q+i),viq8),t8);
          __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
          __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
          dot+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
        { __m128 vip4=_mm_set1_ps(1.f/np), viq4=_mm_set1_ps(1.f/nq);
          __m128 t4=_mm_setzero_ps();
          for (; i+4<=D; i+=4)
            t4=_mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(p+i),vip4),
                            _mm_mul_ps(_mm_loadu_ps(q+i),viq4),t4);
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; i<D; ++i) dot+=(p[i]/np)*(q[i]/nq); }
#elif defined(__AVX2__) && defined(__FMA__)
      { __m256 vip=_mm256_set1_ps(1.f/np), viq=_mm256_set1_ps(1.f/nq);
        __m256 ad=_mm256_setzero_ps(); int i=0;
        for (; i+8<=D; i+=8)
          ad=_mm256_fmadd_ps(_mm256_mul_ps(_mm256_loadu_ps(p+i),vip),
                             _mm256_mul_ps(_mm256_loadu_ps(q+i),viq),ad);
        __m128 lo=_mm256_castps256_ps128(ad),hi=_mm256_extractf128_ps(ad,1);
        __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
        sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); dot=_mm_cvtss_f32(sv);
        { __m128 vip4=_mm_set1_ps(1.f/np), viq4=_mm_set1_ps(1.f/nq);
          __m128 t4=_mm_setzero_ps();
          for (; i+4<=D; i+=4)
            t4=_mm_fmadd_ps(_mm_mul_ps(_mm_loadu_ps(p+i),vip4),
                            _mm_mul_ps(_mm_loadu_ps(q+i),viq4),t4);
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          dot+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; i<D; ++i) dot+=(p[i]/np)*(q[i]/nq); }
#else
      for (int i = 0; i < D; i++) dot += (p[i] / np) * (q[i] / nq);
#endif
      dot = std::max(-1.0f, std::min(1.0f, dot));
      return (1.0f - dot) / 2.0f;
    } else {
      float dist2 = 0.0f;
#if defined(__AVX512F__)
      { __m512 vip=_mm512_set1_ps(1.f/np), viq=_mm512_set1_ps(1.f/nq);
        __m512 ad=_mm512_setzero_ps(); int i=0;
        for (; i+16<=D; i+=16) {
          __m512 d=_mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps(p+i),vip),
                                 _mm512_mul_ps(_mm512_loadu_ps(q+i),viq));
          ad=_mm512_fmadd_ps(d,d,ad);
        }
        dist2=_mm512_reduce_add_ps(ad);
        { __m256 vip8=_mm256_set1_ps(1.f/np), viq8=_mm256_set1_ps(1.f/nq);
          __m256 t8=_mm256_setzero_ps();
          for (; i+8<=D; i+=8) {
            __m256 d=_mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(p+i),vip8),
                                   _mm256_mul_ps(_mm256_loadu_ps(q+i),viq8));
            t8=_mm256_fmadd_ps(d,d,t8); }
          __m128 lo=_mm256_castps256_ps128(t8),hi=_mm256_extractf128_ps(t8,1);
          __m128 r=_mm_add_ps(lo,hi); r=_mm_add_ps(r,_mm_movehl_ps(r,r));
          dist2+=_mm_cvtss_f32(_mm_add_ss(r,_mm_shuffle_ps(r,r,1))); }
        { __m128 vip4=_mm_set1_ps(1.f/np), viq4=_mm_set1_ps(1.f/nq);
          __m128 t4=_mm_setzero_ps();
          for (; i+4<=D; i+=4) {
            __m128 d=_mm_sub_ps(_mm_mul_ps(_mm_loadu_ps(p+i),vip4),
                                _mm_mul_ps(_mm_loadu_ps(q+i),viq4));
            t4=_mm_fmadd_ps(d,d,t4); }
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          dist2+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; i<D; ++i) { float d=p[i]/np-q[i]/nq; dist2+=d*d; } }
#elif defined(__AVX2__) && defined(__FMA__)
      { __m256 vip=_mm256_set1_ps(1.f/np), viq=_mm256_set1_ps(1.f/nq);
        __m256 ad=_mm256_setzero_ps(); int i=0;
        for (; i+8<=D; i+=8) {
          __m256 d=_mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(p+i),vip),
                                 _mm256_mul_ps(_mm256_loadu_ps(q+i),viq));
          ad=_mm256_fmadd_ps(d,d,ad);
        }
        __m128 lo=_mm256_castps256_ps128(ad),hi=_mm256_extractf128_ps(ad,1);
        __m128 sv=_mm_add_ps(lo,hi); sv=_mm_add_ps(sv,_mm_movehl_ps(sv,sv));
        sv=_mm_add_ss(sv,_mm_shuffle_ps(sv,sv,1)); dist2=_mm_cvtss_f32(sv);
        { __m128 vip4=_mm_set1_ps(1.f/np), viq4=_mm_set1_ps(1.f/nq);
          __m128 t4=_mm_setzero_ps();
          for (; i+4<=D; i+=4) {
            __m128 d=_mm_sub_ps(_mm_mul_ps(_mm_loadu_ps(p+i),vip4),
                                _mm_mul_ps(_mm_loadu_ps(q+i),viq4));
            t4=_mm_fmadd_ps(d,d,t4); }
          t4=_mm_add_ps(t4,_mm_movehl_ps(t4,t4));
          dist2+=_mm_cvtss_f32(_mm_add_ss(t4,_mm_shuffle_ps(t4,t4,1))); }
        for (; i<D; ++i) { float d=p[i]/np-q[i]/nq; dist2+=d*d; } }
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

}  // namespace ArcFlare
