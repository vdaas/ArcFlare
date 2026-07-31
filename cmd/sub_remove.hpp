#pragma once
// cmd/sub_remove.hpp — arcflare remove subcommand
#include "common.hpp"
#include <cstdio>
#include <string>

inline int run_remove(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <id>\n"
            "  Marks vector <id> as tombstone.\n"
            "  Call 'arcflare build' to compact tombstones.\n"
            "  Note: internal IDs change after 'arcflare build'.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    uint32_t    id      = 0;
    try {
        id = (uint32_t)std::stoul(argv[2]);
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    if (id >= (uint32_t)idx.size()) {
        fprintf(stderr, "[Error] id=%u out of range (size=%zu)\n", id, idx.size());
        return 1;
    }

    // NOTE: ArcFlareIndex has no isTombstone() public API; double-tombstone guard skipped.
    idx.remove(id);
    fprintf(stderr, "[Remove] id=%u marked as tombstone\n", id);

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    idx.save(graph_path);
    fprintf(stderr, "[Save] -> %s\n", graph_path.c_str());
    return 0;
}
