#pragma once
// cmd/sub_get_object.hpp — arcflare get-object subcommand
#include "cli_common.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

inline int run_get_object(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <idx_dir> <id>\n"
                "  Outputs the fp32 vector stored at internal ID <id>.\n"
                "  Format: comma-separated floats, one line.\n"
                "  Note: internal IDs change after 'arcflare build'.\n",
                argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    uint32_t id;
    try {
        id = parse_u32_arg(argv[2], "id");
    } catch (const std::exception&) {
        fprintf(stderr, "[Error] invalid id: %s\n", argv[2]);
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    const int D = idx.dim();
    const uint16_t* flat = idx.rawFlat();

    if (!flat) {
        fprintf(stderr, "[Error] raw_flat_ is empty (index has no stored vectors)\n");
        return 1;
    }
    if (id >= (uint32_t)idx.nodeCount()) {
        fprintf(stderr, "[Error] id=%u out of range (nodeCount=%zu)\n", id, idx.nodeCount());
        return 1;
    }
    if (!idx.isNodeAlive(id)) {
        fprintf(stderr, "[Error] id=%u is tombstoned (not alive)\n", id);
        return 1;
    }

    const uint16_t* vec = flat + (size_t)id * D;
    for (int j = 0; j < D; ++j) printf("%.6f%c", ArcFlare::fp16_to_float(vec[j]), (j + 1 < D) ? ',' : '\n');

    return 0;
}
