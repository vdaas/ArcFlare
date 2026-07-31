// include/arcflare/MetricType.h
// Distance metric used for ArcFlare index construction and search.
// Controls vector normalization, sign-distance calibration, and final score computation.
#pragma once
namespace ArcFlare {

// L2:            Euclidean squared distance — SIFT, GIST, and other descriptor/histogram datasets.
// Angular/Cosine: cosine similarity — GloVe, NYTimes, and unit-normalized embedding datasets.
//                 Beam search approximates with inner product; final score is (1 - cos) / 2 ∈ [0,1].
//                 Angular and Cosine are treated identically.
// InnerProduct:  raw inner product — reserved; currently handled identically to Angular.
enum class MetricType { L2, Angular, Cosine, InnerProduct };

} // namespace ArcFlare
