// include/arcflare/SetIndex.hpp
// Standalone Jaccard ANN index over sorted uint32 sets (CONTEXT.md D4). Independent of the
// dense Index: CSR storage, exact Jaccard via sorted-merge intersection (AVX2 8x8 block merge,
// galloping for very unequal lengths), optional 1-bit MinHash routing signatures, NN-descent
// kNN graph + alpha-RNG prune, single-layer beam search with exact final rerank.
#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ArcFlare {

// ---- kernels (exposed for tests) -------------------------------------------------------
// a, b: strictly ascending uint32 arrays. Return |A ∩ B|.
uint32_t setIntersectScalar(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb);
// Dispatcher: AVX2 8x8 merge / galloping when compiled with __AVX2__, else scalar.
uint32_t setIntersect(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb);
// 1 - |A∩B|/|A∪B|. Either set empty => 1.0 (matches ann-benchmarks distance.py: J=0).
float setJaccardDist(const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb);
// "avx2" or "scalar": the path setIntersect() was compiled to take.
const char* setKernelName();

// b-bit (b=1) MinHash signature of `bits` bits (bits % 64 == 0) into out[bits/64].
// bit_k = lsb(min_{x in S} fmix32(x ^ seed_k)); empty set => all-ones.
void minhashSigScalar(const uint32_t* items, uint32_t len, uint32_t bits, uint64_t seed, uint64_t* out);
void minhashSig(const uint32_t* items, uint32_t len, uint32_t bits, uint64_t seed, uint64_t* out);
uint32_t sigHamming(const uint64_t* a, const uint64_t* b, uint32_t words);

// ---- index -----------------------------------------------------------------------------
struct SetIndexParams {
    uint32_t R = 48;             // max out-degree
    uint32_t nn_k = 64;          // NN-descent kNN width (recommended >= R; not enforced)
    float    alpha = 1.2f;       // AlphaRNGPruner alpha_base (kappa = 0, tau = 0)
    uint32_t nnd_iters = 12;     // NN-descent max iterations
    float    nnd_delta = 0.001f; // stop when updated fraction < nnd_delta
    uint32_t sig_bits = 0;       // 0 = exact beam (no routing signature); else a multiple of 64 (256 | 512)
    uint32_t n_landmark = 64;    // farthest-first landmarks; best-by-query ones seed the beam
    uint64_t seed = 42;
};

struct SetSearchParams {
    uint32_t ef = 64;       // beam width
    uint32_t rerank = 0;    // sig mode: exact-rerank the best `rerank` pool entries; 0 = whole pool
    uint32_t n_entry = 0;   // landmark seeds per query; 0 = 4
};

// Thread-safety: search() is safe to call concurrently with other search() calls. build() and
// load() mutate the index and must NOT run concurrently with search() (or with each other); the
// caller serializes them. A throwing build()/load() leaves the existing index unchanged; this covers
// validation and pre-build allocation errors only (bad_alloc inside the OpenMP build loops calls
// std::terminate). load() also replaces this object's SetIndexParams with the values stored in the file.
// Determinism: the NN-descent graph depends on the thread count (and scheduling), so two builds
// of the same data can differ slightly in recall; a saved index is reproducible once built.
class SetIndex {
public:
    // Throws std::invalid_argument on params that build()/save()/load() could not honor.
    explicit SetIndex(const SetIndexParams& p = {});
    // The single rule set for construction params (ctor, C API, Python) and for the params stored
    // in a saved file: 0 < R <= 512, nn_k > 0, alpha finite and > 0, sig_bits == 0 or a multiple
    // of 64 up to 1024, nnd_delta finite and >= 0. Throws std::invalid_argument.
    static void validateParams(const SetIndexParams& p);
    ~SetIndex();
    SetIndex(SetIndex&&) noexcept;
    SetIndex& operator=(SetIndex&&) noexcept;

    // CSR input: offsets[n+1] (uint64), items[offsets[n]]. Rows may be unsorted / hold
    // duplicate ids (sorted + uniqued internally). Empty rows are allowed.
    void build(const uint64_t* offsets, const uint32_t* items, uint32_t n, int n_threads = 0);

    // Query may be unsorted / duplicated. Returns min(k, size()) results, ascending 1-J.
    // Thread-safe (per-thread scratch).
    uint32_t search(const uint32_t* q, uint32_t qlen, uint32_t k, const SetSearchParams& sp,
                    uint32_t* out_ids, float* out_dist) const;

    // Batch search over CSR queries (q_off[nq+1], q_items[q_off[nq]]).
    // Writes nq*k ids and distances (padded with UINT32_MAX / 1.0f if < k).
    void searchBatch(const uint64_t* q_off, const uint32_t* q_items, uint32_t nq,
                     uint32_t k, const SetSearchParams& sp, int n_threads,
                     uint32_t* out_ids, float* out_dist) const;

    void save(const std::string& dir) const;
    void load(const std::string& dir);
    uint32_t size() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ArcFlare
