#pragma once
// cmd/sub_remove.hpp — arcflare remove subcommand
#include "cli_common.hpp"
#include <cstdio>
#include <exception>
#include <string>

inline int run_remove(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
                "Usage: %s <idx_dir> <id>\n"
                "  Marks vector <id> as tombstone.\n"
                "  Tombstones are excluded from search; compact via rebuild() in the C++/C/Python API\n"
                "  (or re-run 'arcflare build' from source HDF5 data).\n"
                "  Note: internal IDs change after compaction or 'arcflare build'.\n",
                argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    uint32_t id = 0;
    try {
        id = parse_u32_arg(argv[2], "id");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    if (id >= (uint32_t)idx.nodeCount()) {
        fprintf(stderr, "[Error] id=%u out of range (nodeCount=%zu)\n", id, idx.nodeCount());
        return 1;
    }
    if (!idx.isNodeAlive(id)) {
        fprintf(stderr, "[Error] id=%u is already tombstoned\n", id);
        return 1;
    }

    idx.remove(id);
    fprintf(stderr, "[Remove] id=%u marked as tombstone\n", id);

    save_index_dir(idx, idx_dir);
    fprintf(stderr, "[Save] -> %s/aqindex\n", idx_dir);
    return 0;
}
