#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/*
 * Thread safety:
 *   ArcFlare_Index uses std::shared_mutex internally.
 *   Read operations (arcflare_search, arcflare_search_batch, arcflare_size)
 *   are safe to call concurrently from multiple threads.
 *   Write operations (arcflare_insert, arcflare_insert_batch, arcflare_build_*,
 *   arcflare_rebuild*, arcflare_remove, arcflare_compact_tombstones) acquire
 *   an exclusive lock and may block concurrent readers.
 */
typedef struct ArcFlare_Index ArcFlare_Index;

typedef struct {
    uint32_t id;
    float    distance;
} ArcFlare_SearchResult;

typedef struct {
    // Core search parameters
    int   k;                       // number of nearest neighbors to return
    int   ef;                      // beam width (candidates retained in frontier); 0 = auto
    int   max_visits;              // ef floor when ef == 0 (disables fast path when > 0); 0 = auto
    int   rerank_factor;           // fetch rerank_factor × k candidates for exact reranking; 0 = disabled
    int   rerank_n;                // explicit candidate count for exact reranking (overrides rerank_factor)

    // Cluster probing parameters
    int   n_cluster_probe;         // number of clusters to probe for beam seeding
    int   n_probe;                 // total probe count across 2-level centroid search; 0 = use n_cluster_probe

    // Seeding parameters
    int   seeds;                   // reserved (unused; kept for C ABI layout)
    int   n_cluster_seeds;         // number of clusters to draw seeds from; 0 = auto

    // Early exit thresholds
    float term_eps;                // early exit threshold for float reranking distance; -1 = disabled

    // Cluster scoring cap
    int   cap_cluster_members;     // max members to score per probed cluster; 0 = default (all)

    // WS-A / A3 scan_tier: partition-scan search mode (bypasses the graph beam entirely).
    // > 0 enables scan_tier and sets both the dynamic-eps top-N capacity and the candidate
    // count handed to the fp16 exact rerank pass; n_probe/n_cluster_probe controls how many
    // centroid partitions are scanned. <= 0 = disabled (use the graph beam path, default).
    int   scan_reorder;

    // Beam quantization mode: 0=auto (default), 1=fp16, 2=sq4u.
    int   beam_mode;
} ArcFlare_SearchParams;

ArcFlare_SearchParams arcflare_params_default(void);

/* angular: 0=L2 (Euclidean), 1=Angular (cosine) */
ArcFlare_Index* arcflare_new(int dim, float alpha, int max_edges,
                              int angular, int k_clusters,
                              int n_entry_points, int n_cluster_seeds);
void            arcflare_free(ArcFlare_Index* idx);

int arcflare_build_from_data(ArcFlare_Index* idx,
                              const float* data, int n,
                              int n_threads, int batch_size);
int arcflare_insert_batch(ArcFlare_Index* idx,
                           const float* data, int n, int n_threads);
int arcflare_insert(ArcFlare_Index* idx, const float* vec, uint32_t* id_out);
int arcflare_build_multi_tier(ArcFlare_Index* idx, int routing_pq_m);
int arcflare_encode_new_node(ArcFlare_Index* idx, uint32_t new_id);

int arcflare_save(ArcFlare_Index* idx, const char* dir);
int arcflare_load(ArcFlare_Index** out, const char* dir);

int arcflare_search(ArcFlare_Index* idx,
                     const float* query,
                     const ArcFlare_SearchParams* params,
                     ArcFlare_SearchResult* results_out, int k);
/*
 * arcflare_search_batch: batch search over `nq` queries, parallelised internally
 * (ArcFlareIndex::searchBatchFlat) across up to n_threads OpenMP workers; n_threads <= 0
 * uses the index's configured/omp_get_max_threads() default. When params->scan_reorder > 0
 * and the index has a routing-PQ tier, queries are additionally processed in
 * partition-major batches (scan_tier) for higher throughput at equivalent recall.
 *
 * Error granularity: batch-level, not per-query. A single call either succeeds (return 0,
 * all nq*k rows in results_out populated -- missing neighbours padded with
 * {UINT32_MAX, +inf}) or fails as a whole (return -1, arcflare_last_error() set, no rows
 * written) if the index is not fully built (arcflare_build_multi_tier() not yet called).
 * Matches the semantics shipped by the Python SDK's search_batch() binding.
 */
int arcflare_search_batch(ArcFlare_Index* idx,
                           const float* queries, int nq,
                           const ArcFlare_SearchParams* params,
                           ArcFlare_SearchResult* results_out,
                           int k, int n_threads);

int    arcflare_remove(ArcFlare_Index* idx, uint32_t id);
int    arcflare_rebuild(ArcFlare_Index* idx);
int    arcflare_rebuild_brute_force(ArcFlare_Index* idx, int k_neighbors,
                                     int n_threads, float new_alpha,
                                     int new_max_edges, int k_cross, int n_check);
int    arcflare_rebuild_self(ArcFlare_Index* idx, int k_search, float gamma,
                              int n_threads, float new_alpha, int new_max_edges);
int    arcflare_rebuild_multi_tier(ArcFlare_Index* idx, int k_clusters,
                                    int routing_pq_m, int n_threads);
int    arcflare_rebuild_routing_pq(ArcFlare_Index* idx, int routing_pq_m);
int    arcflare_reorder_locality(ArcFlare_Index* idx, const char* mode);
int    arcflare_compact_tombstones(ArcFlare_Index* idx);
size_t arcflare_size(const ArcFlare_Index* idx);
int    arcflare_dim(const ArcFlare_Index* idx);

/*
 * SetIndex: Jaccard ANN over sets of uint32 ids (independent of ArcFlare_Index).
 * build() takes CSR input: offsets[n+1] (uint64), items[offsets[n]]; rows may be unsorted /
 * hold duplicates. search() writes min(k, size) results (ascending 1-Jaccard) and returns
 * that count, or -1 on error (arcflare_last_error()). search() is safe to call concurrently with
 * other search() calls; build() and load() must not overlap search() or each other. load() replaces
 * the construction params (R, nn_k, sig_bits, alpha, seed, n_landmark) with those stored in the file.
 * sig_bits: 0 = exact beam (default), else a multiple of 64 (1-bit MinHash routing).
 */
typedef struct ArcFlare_SetIndex ArcFlare_SetIndex;

ArcFlare_SetIndex* arcflare_set_new(int R, int nn_k, float alpha, int sig_bits,
                                    int n_landmark, uint64_t seed);
void               arcflare_set_free(ArcFlare_SetIndex* idx);
int                arcflare_set_build(ArcFlare_SetIndex* idx, const uint64_t* offsets,
                                      const uint32_t* items, uint32_t n, int n_threads);
int                arcflare_set_search(const ArcFlare_SetIndex* idx, const uint32_t* q, uint32_t qlen,
                                       int k, int ef, int rerank, int n_entry,
                                       uint32_t* ids_out, float* dist_out);
int                arcflare_set_save(const ArcFlare_SetIndex* idx, const char* dir);
int                arcflare_set_load(ArcFlare_SetIndex* idx, const char* dir);
size_t             arcflare_set_size(const ArcFlare_SetIndex* idx);

const char* arcflare_last_error(void);

/* ═══════════════════════════════════════════════════════════════════════════
 * Unified Public API (Config / AdvancedConfig / SearchConfig + Hamming)
 * ═══════════════════════════════════════════════════════════════════════════ */

typedef enum {
    ARCFLARE_METRIC_L2            = 0,
    ARCFLARE_METRIC_COSINE        = 1,
    ARCFLARE_METRIC_INNER_PRODUCT = 2,
    ARCFLARE_METRIC_HAMMING       = 3
} ArcFlare_Metric;

typedef enum {
    ARCFLARE_QUANT_AUTO       = 0,
    ARCFLARE_QUANT_SQ4U       = 1,
    ARCFLARE_QUANT_PERDIM_SQ8 = 2,
    ARCFLARE_QUANT_FP16       = 3
} ArcFlare_Quantization;

typedef struct {
    float    alpha;
    int      m0;
    int      upper_m;
    int      keep_pruned;
    int      pca_dim;
    int      reorder;
    uint64_t seed;
    int      n_threads;
    int      batch_size;
    int      k_clusters;
    int      n_entry_points;
    int      n_cluster_seeds;
    int      ood_k_use;
    int      ood_max_extra_deg;
    int      ood_max_total_deg;
} ArcFlare_AdvancedConfig;

typedef struct {
    int                     dimension;       /* element count, or bits (% 8 == 0) for Hamming */
    ArcFlare_Metric         metric;
    int                     m;
    int                     ef_construction;
    ArcFlare_Quantization   quantization;
    ArcFlare_AdvancedConfig advanced;
} ArcFlare_Config;

typedef struct {
    int   rerank_n;
    float term_eps;
    int   hnsw_seed;
    int   pf2hop;
    int   n_probe;
    int   max_visits;
    int   rerank_factor;
    int   n_cluster_probe;
    int   n_cluster_seeds;
    int   cap_cluster_members;
    float adaptive_probe_ratio;
    int   presort_seed_mult;
    int   scan_reorder;
} ArcFlare_AdvancedSearchConfig;

typedef struct {
    int                           k;
    int                           ef;
    int                           n_threads;
    ArcFlare_AdvancedSearchConfig advanced;
} ArcFlare_SearchConfig;

ArcFlare_AdvancedConfig       arcflare_advanced_config_default(void);
ArcFlare_Config               arcflare_config_default(int dimension, ArcFlare_Metric metric);
ArcFlare_AdvancedSearchConfig arcflare_advanced_search_config_default(void);
ArcFlare_SearchConfig         arcflare_search_config_default(int k, int ef);

ArcFlare_Index* arcflare_create(const ArcFlare_Config* cfg);
int arcflare_build_f32(ArcFlare_Index* idx, const float* data, size_t n);
int arcflare_build_u8(ArcFlare_Index* idx, const uint8_t* data, size_t n);
int arcflare_build_binary(ArcFlare_Index* idx, const uint8_t* data, size_t n);
int arcflare_build_ood_f32(ArcFlare_Index* idx,
                           const float* data, size_t n,
                           const float* learn_data, size_t n_learn,
                           const int32_t* learn_nbrs, int k_nbrs);

int arcflare_query(ArcFlare_Index* idx,
                   const float* query,
                   const ArcFlare_SearchConfig* cfg,
                   ArcFlare_SearchResult* out);
int arcflare_query_batch(ArcFlare_Index* idx,
                         const float* queries, size_t nq,
                         const ArcFlare_SearchConfig* cfg,
                         ArcFlare_SearchResult* out);
int arcflare_query_binary(ArcFlare_Index* idx,
                          const uint8_t* query,
                          const ArcFlare_SearchConfig* cfg,
                          ArcFlare_SearchResult* out);
int arcflare_query_binary_batch(ArcFlare_Index* idx,
                                const uint8_t* queries, size_t nq,
                                const ArcFlare_SearchConfig* cfg,
                                ArcFlare_SearchResult* out);

int arcflare_insert_binary(ArcFlare_Index* idx, const uint8_t* vec, uint32_t* id_out);
int arcflare_save_unified(const ArcFlare_Index* idx, const char* dir);
int arcflare_load_unified(ArcFlare_Index** out, const char* dir);

#ifdef __cplusplus
}
#endif
