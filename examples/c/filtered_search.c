#include "arcflare_c.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 500;
    const int dim = 64;
    int exit_code = 1;
    ArcFlare_Index* idx = NULL;
    uint64_t* bits = NULL;
    ArcFlare_Filter* f_env = NULL;
    ArcFlare_Filter* f_score = NULL;
    ArcFlare_Filter* f_expr = NULL;

    float* data = (float*)malloc(n * (size_t)dim * sizeof(float));
    if (!data) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }
    srand(42);
    for (size_t i = 0; i < n * (size_t)dim; ++i) {
        data[i] = (float)rand() / (float)RAND_MAX;
    }

    ArcFlare_Config cfg = arcflare_config_default(dim, ARCFLARE_METRIC_L2);
    idx = arcflare_create(&cfg);
    if (!idx || arcflare_build_f32(idx, data, n) != 0) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        goto cleanup;
    }

    /* 1. String & numeric attribute Filter AST */
    for (uint32_t i = 0; i < (uint32_t)n; ++i) {
        if (arcflare_set_attr_str(idx, i, "env", (i % 2u == 0u) ? "prod" : "dev") != 0 ||
            arcflare_set_attr_double(idx, i, "score", (double)i) != 0) {
            fprintf(stderr, "error: %s\n", arcflare_last_error());
            goto cleanup;
        }
    }
    f_env = arcflare_filter_eq_str("env", "prod");
    f_score = arcflare_filter_between_double("score", 100.0, 400.0);
    f_expr = (f_env && f_score) ? arcflare_filter_and(f_env, f_score) : NULL;
    if (!f_expr) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        goto cleanup;
    }
    ArcFlare_SearchConfig sc = arcflare_search_config_default(5, 64);
    ArcFlare_SearchResult ast_hits[5];
    int got = arcflare_query_filter(idx, data, f_expr, &sc, ast_hits);
    if (got <= 0) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        goto cleanup;
    }
    printf("c filtered_search (AST) got=%d top-1 id=%u dist=%.4f\n", got, ast_hits[0].id, ast_hits[0].distance);

    /* 2. Zero-copy bitset filter */
    const size_t n_words = (n + 63u) / 64u;
    bits = (uint64_t*)calloc(n_words, sizeof(uint64_t));
    if (!bits) {
        fprintf(stderr, "error: out of memory\n");
        goto cleanup;
    }
    for (size_t i = 0; i < n; i += 2) {
        bits[i >> 6] |= (uint64_t)1 << (i & 63u);
    }
    ArcFlare_FilterView fv = arcflare_filter_view_bitset(bits, n, ARCFLARE_FILTER_EXTERNAL, 0);
    uint32_t out_ids[5] = {0};
    float out_dists[5] = {0};
    if (arcflare_query_filtered_flat(idx, data, &fv, &sc, out_ids, out_dists) != 0) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        goto cleanup;
    }
    printf("c filtered_search (bitset) top-1 id=%u dist=%.4f\n", out_ids[0], out_dists[0]);
    exit_code = 0;

cleanup:
    arcflare_filter_free(f_expr);
    arcflare_filter_free(f_score);
    arcflare_filter_free(f_env);
    free(bits);
    arcflare_free(idx);
    free(data);
    return exit_code;
}
