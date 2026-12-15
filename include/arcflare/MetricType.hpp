// include/arcflare/MetricType.hpp
// Distance metric used for ArcFlare index construction and search.
// Controls vector normalization, sign-distance calibration, and final score computation.
#pragma once
namespace ArcFlare {

// L2:            Euclidean distance (returned values are not squared) — SIFT, GIST, and other descriptor/histogram datasets.
// Angular/Cosine: cosine similarity — GloVe, NYTimes, and unit-normalized embedding datasets.
//                 Beam search approximates with inner product; the returned distance is the Euclidean
//                 distance between the unit-normalized vectors, sqrt(2 (1 - cos)) ∈ [0,2].
//                 Angular and Cosine are treated identically.
// InnerProduct:  Maximum Inner Product Search (MIPS), minimizing -dot(q, x).
enum class MetricType { L2, Angular, Cosine, InnerProduct };

[[nodiscard]] inline constexpr bool isAngularMetric(MetricType m) noexcept {
    return m == MetricType::Angular || m == MetricType::Cosine;
}

} // namespace ArcFlare
