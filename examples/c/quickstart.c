#include "arcflare_c.h"

#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const size_t n = 500;
    const int dim = 64;
    float* data = (float*)malloc(n * (size_t)dim * sizeof(float));
    srand(42);
    for (size_t i = 0; i < n * (size_t)dim; ++i) {
        data[i] = (float)rand() / (float)RAND_MAX;
    }

    ArcFlare_Config cfg = arcflare_config_default(dim, ARCFLARE_METRIC_L2);
    ArcFlare_Index* idx = arcflare_create(&cfg);
    if (!idx || arcflare_build_f32(idx, data, n) != 0) {
        fprintf(stderr, "error: %s\n", arcflare_last_error());
        free(data);
        return 1;
    }

    ArcFlare_SearchConfig sc = arcflare_search_config_default(10, 64);
    ArcFlare_SearchResult hits[10];
    int got = arcflare_query(idx, data, &sc, hits);
    printf("c quickstart got=%d top-1 id=%u dist=%.4f\n", got, hits[0].id, hits[0].distance);

    arcflare_free(idx);
    free(data);
    return 0;
}
