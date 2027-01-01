// include/arcflare/BinaryIndex.hpp
// Native HNSW index for packed binary vectors (uint8_t bytes) under exact Hamming distance.
// Self-contained to guarantee zero overhead or layout changes to float/SQ4U/PerDimSQ8 paths.
#pragma once

#include "arcflare/AlignedAlloc.hpp"
#include "arcflare/Filter.hpp"

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <string>
#include <vector>

namespace ArcFlare {

struct BinaryBuildParams {
    int M = 32;
    int M0 = 0;       // 0 = 2 * M
    int M_upper = 16; // 0 = M
    int ef_construction = 200;
    float alpha = 1.0f;
    bool keep_pruned = false;
    uint64_t seed = 42;
    int n_threads = 1;   // <= 0 uses omp_get_max_threads()
    bool reorder = true; // Gorder locality reorder post-build
};

class BinaryIndex {
public:
    explicit BinaryIndex(size_t num_bytes);

    size_t numBytes() const noexcept { return num_bytes_; }
    size_t strideWords() const noexcept { return stride_words_; }
    size_t size() const noexcept { return n_; }
    size_t liveSize() const noexcept { return live_count_; }

    // Build index from contiguous [n x num_bytes_] uint8_t array (does not mutate data).
    void build(const uint8_t* data, size_t n, const BinaryBuildParams& params = {});

    // Dynamic single-vector insert; returns assigned external ID.
    uint32_t insert(const uint8_t* vec);

    // Tombstone removal by external ID; returns false if invalid or already removed.
    bool remove(uint32_t ext_id);

    // Replace an existing live external ID's vector (tombstone old + insert preserving ext_id).
    bool update(uint32_t ext_id, const uint8_t* vec);

    // Rebuild compact search caches after dynamic mutations.
    void flush();

    // Single-query exact-Hamming HNSW search (1T hot path).
    // Writes up to k external IDs into out_ids (remainder padded with -1 if live < k).
    // Returns number of valid results written (<= k).
    int searchSingle1T(const uint8_t* query, int k, int ef, int64_t* out_ids, uint32_t* out_dists = nullptr,
                       float term_eps = -1.0f) const;

    // Batch search over nq queries [nq x num_bytes_].
    void searchBatch(const uint8_t* queries, size_t nq, int k, int ef, int64_t* out_ids, uint32_t* out_dists = nullptr,
                     int n_threads = 0, float term_eps = -1.0f) const;

    // Cold-split filtered Hamming search (implemented in src/IndexFiltered.cpp & src/FilteredScan.cpp).
    int searchFiltered(const uint8_t* query, const FilterView& filter, int k, int ef, FilteredSearchScratch& scratch,
                       int64_t* out_ids, uint32_t* out_dists = nullptr, float term_eps = -1.0f) const;
    void searchBatchFiltered(const uint8_t* queries, size_t nq, const FilterView* filters, size_t n_filters, int k,
                             int ef, int64_t* out_ids, uint32_t* out_dists = nullptr, int n_threads = 0,
                             float term_eps = -1.0f) const;
    int filteredExactScanImpl(const uint8_t* query, const uint32_t* ids, size_t n_ids, int k_out, int64_t* out_ids,
                              uint32_t* out_dists) const;

    void save(const std::string& path) const;
    void load(const std::string& path);

private:
    size_t num_bytes_ = 0;
    size_t stride_words_ = 0;
    size_t n_ = 0;
    size_t live_count_ = 0;

    int M_ = 32;
    int M0_ = 64;
    int M_upper_ = 16;
    int efc_ = 200;
    float alpha_ = 1.0f;
    bool keep_pruned_ = false;
    uint64_t seed_ = 42;

    size_t l0_stride_ = 0; // uint32_t stride per node on level 0 (64B-aligned)
    size_t up_stride_ = 0; // uint32_t stride per upper layer (M_upper_ + 1)
    uint32_t entry_point_ = 0;
    int max_level_ = -1;

    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> codes_;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> l0_;
    std::vector<uint8_t> levels_;
    std::vector<std::vector<uint32_t>> up_;
    std::vector<uint8_t> deleted_;
    std::vector<uint32_t> internal_to_external_;
    std::vector<uint32_t> external_to_internal_;

    // Search-only compact upper-layer caches (rebuilt on build()/load(), cleared on insert()).
    mutable std::shared_mutex rw_mu_;
    std::vector<uint64_t, AlignedAlloc<uint64_t, 64>> upper_codes_;
    std::vector<uint32_t> gid_to_up_uid_;
    std::vector<uint32_t> up_uid_to_gid_;
    std::vector<uint32_t> up_off_;
    std::vector<uint32_t, AlignedAlloc<uint32_t, 64>> up_nbrs_;

    void packVector(const uint8_t* src, uint64_t* dst) const noexcept;
    const uint64_t* codePtr(uint32_t internal_id) const noexcept {
        return codes_.data() + static_cast<size_t>(internal_id) * stride_words_;
    }
    uint64_t* codePtrMut(uint32_t internal_id) noexcept {
        return codes_.data() + static_cast<size_t>(internal_id) * stride_words_;
    }
    void reorderBFS();
    void reorderGorder();
    void rebuildSearchCaches();
    void clearSearchCaches() noexcept;
    uint32_t insertLocked(const uint8_t* vec, uint32_t ext_id, bool reuse_ext_id);
    int searchFilteredLocked(const uint8_t* query, const FilterView& filter, int k, int ef,
                             FilteredSearchScratch& scratch, int64_t* out_ids, uint32_t* out_dists,
                             float term_eps) const;
};

} // namespace ArcFlare
