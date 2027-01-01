#include "arcflare_c.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 500;
    const int bits = 256;
    const size_t row_bytes = (size_t)(bits / 8);
    int exit_code = 1;
    ArcFlare_Index* idx = NULL;

    uint8_t* data = (uint8_t*)malloc(n * row_bytes);
    if (!data) {
        fprintf(stderr, "error: out of memory\n");
        return 1;
    }
    srand(7);
    for (size_t i = 0; i < n * row_bytes; ++i) {
        data[i] = (uint8_t)(rand() & 0xFF);
    }

    ArcFlare_Config cfg = arcflare_config_default(bits, ARCFLARE_METRIC_HAMMING);
    idx = arcflare_create(&cfg);
    if (!idx || arcflare_build_binary(idx, data, n) != 0) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        goto cleanup;
    }

    ArcFlare_SearchConfig sc = arcflare_search_config_default(5, 64);
    ArcFlare_SearchResult hits[5];
    int got = arcflare_query_binary(idx, data + 3 * row_bytes, &sc, hits);
    if (got <= 0) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        goto cleanup;
    }
    printf("c hamming got=%d top-1 id=%u dist=%.0f\n", got, hits[0].id, hits[0].distance);
    exit_code = 0;

cleanup:
    arcflare_free(idx);
    free(data);
    return exit_code;
}
