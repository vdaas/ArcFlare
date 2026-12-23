#pragma once
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/*
 * Thread safety:
 *   ArcFlare_Index uses std::shared_mutex internally.
 *   Read operations (arcflare_query*, arcflare_size, arcflare_dim, arcflare_save)
 *   are safe to call concurrently from multiple threads.
 *   Write operations (arcflare_build_*, arcflare_insert*, arcflare_remove) acquire
 *   an exclusive lock and may block concurrent readers.
 */
typedef struct ArcFlare_Index ArcFlare_Index;

typedef struct {
    uint32_t id;
    float distance;
} ArcFlare_SearchResult;

typedef enum {
    ARCFLARE_METRIC_L2 = 0,
    ARCFLARE_METRIC_COSINE = 1,
    ARCFLARE_METRIC_INNER_PRODUCT = 2,
    ARCFLARE_METRIC_HAMMING = 3
} ArcFlare_Metric;

typedef enum {
    ARCFLARE_QUANT_AUTO = 0,       /* SQ4U for dense (PerDimSQ8 for IP dim<=256), binary for Hamming */
    ARCFLARE_QUANT_SQ4U = 1,       /* 4-bit symmetric scalar quantization + fast-scan (peak QPS default) */
    ARCFLARE_QUANT_PERDIM_SQ8 = 2, /* Per-dimension 8-bit quantization (strong on OOD / high-dim IP) */
    ARCFLARE_QUANT_FP16 = 3,       /* Uncompressed FP16 beam (no extra quantization store) */
    ARCFLARE_QUANT_RABITQ1 = 4,    /* Opt-in 1-bit inline RaBitQ (~4x lower quantizer RAM) */
    ARCFLARE_QUANT_RABITQ4 = 5,    /* Opt-in ExRaBitQ (1+3 bit) full-dim quantization (high-D / max recall) */
    ARCFLARE_QUANT_UINT7 = 6       /* Opt-in 7-bit unsigned affine quantization (L2 / Cosine) */
} ArcFlare_Quantization;

typedef enum {
    ARCFLARE_REORDER_AUTO = 0,
    ARCFLARE_REORDER_NONE = 1,
    ARCFLARE_REORDER_BFS = 2,
    ARCFLARE_REORDER_RCM = 3,
    ARCFLARE_REORDER_GORDER = 4
} ArcFlare_ReorderMode;

typedef struct {
    float alpha;
    int m0;
    int upper_m;
    int keep_pruned;
    int pca_dim;
    int reorder;
    ArcFlare_ReorderMode reorder_mode;
    uint64_t seed;
    int n_threads;
    int batch_size;
    int k_clusters;
    int n_entry_points;
    int n_cluster_seeds;
    int ood_k_use;
    int ood_max_extra_deg;
    int ood_max_total_deg;
} ArcFlare_AdvancedConfig;

typedef struct {
    int dimension; /* element count, or bits (% 8 == 0) for Hamming */
    ArcFlare_Metric metric;
    int m;
    int ef_construction;
    ArcFlare_Quantization quantization;
    ArcFlare_AdvancedConfig advanced;
} ArcFlare_Config;

typedef struct {
    int rerank_n;
    float term_eps;
    int hnsw_seed;
    int pf2hop;
    int n_probe;
    int max_visits;
    int rerank_factor;
    int n_cluster_probe;
    int n_cluster_seeds;
    int cap_cluster_members;
    float adaptive_probe_ratio;
    int presort_seed_mult;
    int scan_reorder;
} ArcFlare_AdvancedSearchConfig;

typedef struct {
    int k;
    int ef;
    int n_threads;
    ArcFlare_AdvancedSearchConfig advanced;
} ArcFlare_SearchConfig;

ArcFlare_AdvancedConfig arcflare_advanced_config_default(void);
ArcFlare_Config arcflare_config_default(int dimension, ArcFlare_Metric metric);
ArcFlare_AdvancedSearchConfig arcflare_advanced_search_config_default(void);
ArcFlare_SearchConfig arcflare_search_config_default(int k, int ef);

ArcFlare_Index* arcflare_create(const ArcFlare_Config* cfg);
void arcflare_free(ArcFlare_Index* idx);

int arcflare_build_f32(ArcFlare_Index* idx, const float* data, size_t n);
int arcflare_build_u8(ArcFlare_Index* idx, const uint8_t* data, size_t n);
int arcflare_build_binary(ArcFlare_Index* idx, const uint8_t* data, size_t n);
int arcflare_build_ood_f32(ArcFlare_Index* idx, const float* data, size_t n, const float* learn_data, size_t n_learn,
                           const int32_t* learn_nbrs, int k_nbrs);
int arcflare_build_ood_u8(ArcFlare_Index* idx, const uint8_t* data, size_t n, const float* learn_data, size_t n_learn,
                          const int32_t* learn_nbrs, int k_nbrs);

int arcflare_insert(ArcFlare_Index* idx, const float* vec, uint32_t* id_out);
int arcflare_insert_batch(ArcFlare_Index* idx, const float* data, size_t n, int n_threads);
int arcflare_insert_binary(ArcFlare_Index* idx, const uint8_t* vec, uint32_t* id_out);
int arcflare_remove(ArcFlare_Index* idx, uint32_t id);

int arcflare_query(ArcFlare_Index* idx, const float* query, const ArcFlare_SearchConfig* cfg,
                   ArcFlare_SearchResult* out);
int arcflare_query_batch(ArcFlare_Index* idx, const float* queries, size_t nq, const ArcFlare_SearchConfig* cfg,
                         ArcFlare_SearchResult* out);
int arcflare_query_binary(ArcFlare_Index* idx, const uint8_t* query, const ArcFlare_SearchConfig* cfg,
                          ArcFlare_SearchResult* out);
int arcflare_query_binary_batch(ArcFlare_Index* idx, const uint8_t* queries, size_t nq,
                                const ArcFlare_SearchConfig* cfg, ArcFlare_SearchResult* out);

/* Zero-copy, zero-allocation flat query paths (caller provides output buffers). */
int arcflare_query_flat(ArcFlare_Index* idx, const float* query, const ArcFlare_SearchConfig* cfg, uint32_t* ids_out,
                        float* dists_out);
int arcflare_query_batch_flat(ArcFlare_Index* idx, const float* queries, size_t nq, const ArcFlare_SearchConfig* cfg,
                              uint32_t* ids_out, float* dists_out);
int arcflare_query_binary_flat(ArcFlare_Index* idx, const uint8_t* query, const ArcFlare_SearchConfig* cfg,
                               int64_t* ids_out, uint32_t* dists_out);
int arcflare_query_binary_batch_flat(ArcFlare_Index* idx, const uint8_t* queries, size_t nq,
                                     const ArcFlare_SearchConfig* cfg, int64_t* ids_out, uint32_t* dists_out);

/* ── Filtered Search (0.0% regression on unfiltered paths) ────────────────── */
typedef enum { ARCFLARE_FILTER_INTERNAL = 0, ARCFLARE_FILTER_EXTERNAL = 1 } ArcFlare_FilterScope;

typedef enum {
    ARCFLARE_FILTER_NONE = 0,
    ARCFLARE_FILTER_BITMASK = 1,
    ARCFLARE_FILTER_ID_LIST = 2,
    ARCFLARE_FILTER_CALLBACK = 3
} ArcFlare_FilterMode;

typedef int (*ArcFlare_FilterCallback)(const void* ctx, uint32_t id);

typedef struct {
    ArcFlare_FilterMode mode;
    ArcFlare_FilterScope scope;
    int invert;
    const void* ptr;
    size_t count;
    ArcFlare_FilterCallback callback;
} ArcFlare_FilterView;

ArcFlare_FilterView arcflare_filter_view_none(void);
ArcFlare_FilterView arcflare_filter_view_bitset(const uint64_t* bits, size_t n_bits, ArcFlare_FilterScope scope,
                                                int invert);
ArcFlare_FilterView arcflare_filter_view_ids(const uint32_t* ids, size_t n_ids, ArcFlare_FilterScope scope);

int arcflare_set_attr_int(ArcFlare_Index* idx, uint32_t id, const char* field, int64_t val);
int arcflare_set_attr_double(ArcFlare_Index* idx, uint32_t id, const char* field, double val);
int arcflare_set_attr_str(ArcFlare_Index* idx, uint32_t id, const char* field, const char* val);
int arcflare_remove_attrs(ArcFlare_Index* idx, uint32_t id);

int arcflare_query_filtered_flat(ArcFlare_Index* idx, const float* query, const ArcFlare_FilterView* filter,
                                 const ArcFlare_SearchConfig* cfg, uint32_t* ids_out, float* dists_out);
int arcflare_query_batch_filtered_flat(ArcFlare_Index* idx, const float* queries, size_t nq,
                                       const ArcFlare_FilterView* filters, size_t n_filters,
                                       const ArcFlare_SearchConfig* cfg, uint32_t* ids_out, float* dists_out);
int arcflare_query_binary_filtered_flat(ArcFlare_Index* idx, const uint8_t* query, const ArcFlare_FilterView* filter,
                                        const ArcFlare_SearchConfig* cfg, int64_t* ids_out, uint32_t* dists_out);
int arcflare_query_binary_batch_filtered_flat(ArcFlare_Index* idx, const uint8_t* queries, size_t nq,
                                              const ArcFlare_FilterView* filters, size_t n_filters,
                                              const ArcFlare_SearchConfig* cfg, int64_t* ids_out, uint32_t* dists_out);

/* Declarative Boolean Filter AST over string/numeric attributes (set_attr_*). */
typedef struct ArcFlare_Filter ArcFlare_Filter;

void arcflare_filter_free(ArcFlare_Filter* f);

ArcFlare_Filter* arcflare_filter_eq_int(const char* field, int64_t val);
ArcFlare_Filter* arcflare_filter_eq_double(const char* field, double val);
ArcFlare_Filter* arcflare_filter_eq_str(const char* field, const char* val);
ArcFlare_Filter* arcflare_filter_ne_int(const char* field, int64_t val);
ArcFlare_Filter* arcflare_filter_ne_double(const char* field, double val);
ArcFlare_Filter* arcflare_filter_ne_str(const char* field, const char* val);
ArcFlare_Filter* arcflare_filter_lt_int(const char* field, int64_t val);
ArcFlare_Filter* arcflare_filter_lt_double(const char* field, double val);
ArcFlare_Filter* arcflare_filter_le_int(const char* field, int64_t val);
ArcFlare_Filter* arcflare_filter_le_double(const char* field, double val);
ArcFlare_Filter* arcflare_filter_gt_int(const char* field, int64_t val);
ArcFlare_Filter* arcflare_filter_gt_double(const char* field, double val);
ArcFlare_Filter* arcflare_filter_ge_int(const char* field, int64_t val);
ArcFlare_Filter* arcflare_filter_ge_double(const char* field, double val);
ArcFlare_Filter* arcflare_filter_between_int(const char* field, int64_t lo, int64_t hi);
ArcFlare_Filter* arcflare_filter_between_double(const char* field, double lo, double hi);
ArcFlare_Filter* arcflare_filter_in_int(const char* field, const int64_t* vals, size_t n);
ArcFlare_Filter* arcflare_filter_in_double(const char* field, const double* vals, size_t n);
ArcFlare_Filter* arcflare_filter_in_str(const char* field, const char* const* vals, size_t n);
ArcFlare_Filter* arcflare_filter_and(const ArcFlare_Filter* a, const ArcFlare_Filter* b);
ArcFlare_Filter* arcflare_filter_or(const ArcFlare_Filter* a, const ArcFlare_Filter* b);
ArcFlare_Filter* arcflare_filter_not(const ArcFlare_Filter* a);

int arcflare_query_filter(ArcFlare_Index* idx, const float* query, const ArcFlare_Filter* filter,
                          const ArcFlare_SearchConfig* cfg, ArcFlare_SearchResult* out);
int arcflare_query_batch_filter(ArcFlare_Index* idx, const float* queries, size_t nq, const ArcFlare_Filter* filter,
                                const ArcFlare_SearchConfig* cfg, uint32_t* ids_out, float* dists_out);
int arcflare_query_binary_filter(ArcFlare_Index* idx, const uint8_t* query, const ArcFlare_Filter* filter,
                                 const ArcFlare_SearchConfig* cfg, ArcFlare_SearchResult* out);
int arcflare_query_binary_batch_filter(ArcFlare_Index* idx, const uint8_t* queries, size_t nq,
                                       const ArcFlare_Filter* filter, const ArcFlare_SearchConfig* cfg,
                                       int64_t* ids_out, uint32_t* dists_out);

int arcflare_save(const ArcFlare_Index* idx, const char* dir);
int arcflare_load(ArcFlare_Index** out, const char* dir);
size_t arcflare_size(const ArcFlare_Index* idx);
int arcflare_dim(const ArcFlare_Index* idx);
ArcFlare_Metric arcflare_metric(const ArcFlare_Index* idx);
ArcFlare_Quantization arcflare_resolved_quantization(const ArcFlare_Index* idx);

/*
 * SetIndex: Jaccard ANN over sets of uint32 ids (independent of ArcFlare_Index).
 */
typedef struct ArcFlare_SetIndex ArcFlare_SetIndex;

ArcFlare_SetIndex* arcflare_set_new(int R, int nn_k, float alpha, int sig_bits, int n_landmark, uint64_t seed);
void arcflare_set_free(ArcFlare_SetIndex* idx);
int arcflare_set_build(ArcFlare_SetIndex* idx, const uint64_t* offsets, const uint32_t* items, uint32_t n,
                       int n_threads);
int arcflare_set_search(const ArcFlare_SetIndex* idx, const uint32_t* q, uint32_t qlen, int k, int ef, int rerank,
                        int n_entry, uint32_t* ids_out, float* dist_out);
int arcflare_set_save(const ArcFlare_SetIndex* idx, const char* dir);
int arcflare_set_load(ArcFlare_SetIndex* idx, const char* dir);
size_t arcflare_set_size(const ArcFlare_SetIndex* idx);

const char* arcflare_last_error(void);

#ifdef __cplusplus
}
#endif
