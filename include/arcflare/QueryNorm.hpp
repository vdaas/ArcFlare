// include/arcflare/QueryNorm.hpp
//
// Shared constants/helpers for L2-normalizing vectors with a very small norm (Angular / Cosine metrics).
#pragma once
#include <cfloat>
#include <cmath>
#include <cstddef>

namespace ArcFlare {

// Angular queries are normalized when the fp32 sum of squares exceeds this. It used to be 1e-12f, which left
// queries with |q| < 1e-6 unnormalized (reported distances wrong, ranking fine). Only the value of the compared
// constant changed, not the emitted instructions. At 1e-30 (|q| > 1e-15) the squares stay normal fp32 numbers,
// so 1/sqrt(norm2) is as accurate as for ordinary queries. A query below that (and the zero query) is left as is.
inline constexpr float kQueryNormSqMin = 1e-30f;

// 1/|v| computed in double (a float sum of squares underflows for |v| < ~1e-19). Returns 0 for a zero vector or any
// non-finite component, in which case the caller stores / uses the vector as it is. Build and insertBatch use this
// for vectors whose fp32 |v|^2 < 1e-12 so that a tiny non-zero vector is normalized instead of stored as zeros
// (a zero row is a hole: fixHoleTombstones() tombstones it on load()).
inline double tiny_inv_norm(const float* v, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!(std::fabs(v[i]) <= FLT_MAX)) return 0.0;
        s += static_cast<double>(v[i]) * static_cast<double>(v[i]);
    }
    return s > 0.0 ? 1.0 / std::sqrt(s) : 0.0;
}

}  // namespace ArcFlare
