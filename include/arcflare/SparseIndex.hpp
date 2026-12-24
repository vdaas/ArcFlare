// include/arcflare/SparseIndex.hpp
// Standalone weighted Sparse Inner-Product ANN index (Seismic/BMP-style Block-Max SIMD inverted index).
// Supports 8-bit quantized posting weights, segment block-max upper-bound skipping, query-term pruning,
// AVX-512/AVX2/SSE2 accumulation + exact float32 rerank, OpenMP batch search, and binary save/load.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ArcFlare {

struct SparseIndexParams {
    uint32_t block_size = 4096; // documents per segment/block for L1-resident accumulation & upper-bound pruning
    float min_weight = 0.0f;    // drop postings with |value| <= min_weight during build (0.0 = keep all non-zero)
    float inv_keep_mass =
        1.0f; // fraction of each document's L1 weight mass to index in inverted postings (0 < mass <= 1.0)
};

struct SparseSearchParams {
    float query_mass_ratio =
        1.0f;                // keep largest |q_i| terms covering this fraction of query L1 mass (0 < ratio <= 1.0)
    float heap_relax = 1.0f; // block-max pruning factor (1.0 = safe/exact bound, < 1.0 = faster approximate)
    uint32_t rerank = 0;     // exact float32 rerank pool size (0 = auto: max(k * 4, 64))
};

// Thread-safety: search() and searchBatch() are safe to call concurrently with other search() calls
// (per-thread scratch). build() and load() mutate the index and must NOT run concurrently with search().
class SparseIndex {
public:
    explicit SparseIndex(const SparseIndexParams& p = {});
    ~SparseIndex();
    SparseIndex(SparseIndex&&) noexcept;
    SparseIndex& operator=(SparseIndex&&) noexcept;
    SparseIndex(const SparseIndex&) = delete;
    SparseIndex& operator=(const SparseIndex&) = delete;

    // CSR input: offsets[n+1] (uint64), indices[offsets[n]] (uint32), values[offsets[n]] (float32).
    // Rows may be unsorted or contain duplicate term indices (sorted and summed internally).
    // Empty rows are allowed.
    void build(const uint64_t* offsets, const uint32_t* indices, const float* values, uint32_t n, int n_threads = 0);

    // Query may be unsorted / duplicated. Returns min(k, size()) results sorted descending by inner product.
    uint32_t search(const uint32_t* q_indices, const float* q_values, uint32_t qlen, uint32_t k,
                    const SparseSearchParams& sp, uint32_t* out_ids, float* out_scores) const;

    // Batch search over CSR queries (q_off[nq+1], q_indices[q_off[nq]], q_values[q_off[nq]]).
    // Writes nq*k ids and scores (padded with UINT32_MAX / 0.0f if size() < k).
    void searchBatch(const uint64_t* q_off, const uint32_t* q_indices, const float* q_values, uint32_t nq, uint32_t k,
                     const SparseSearchParams& sp, int n_threads, uint32_t* out_ids, float* out_scores) const;

    void save(const std::string& dir) const;
    void load(const std::string& dir);

    uint32_t size() const;
    uint32_t dim() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ArcFlare
