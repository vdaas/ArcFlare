#pragma once
// cmd/sub_remove.hpp — arcflare remove subcommand
#include "cli_args.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <exception>
#include <string>

inline int run_remove(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.size() < 2) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> <id> [--json] [-q]\n"
                "  Marks vector <id> as tombstone in a legacy or Unified index.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    try {
        const uint32_t id = parse_u32_arg(pa.pos[1], "id");
        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            if (!idx.remove(id)) {
                fprintf(stderr, "[Error] id=%u invalid or already tombstoned\n", id);
                return 1;
            }
            idx.save(idx_dir);
            if (pa.json)
                printf("{\"ok\":true,\"id\":%u,\"size\":%zu}\n", id, idx.size());
            else
                cli_log("[Remove] id=%u marked as tombstone\n", id);
            return 0;
        }

        cli_log("[Load] index from %s...\n", idx_dir.c_str());
        auto idx = load_index(idx_dir);
        if (static_cast<size_t>(id) >= idx.nodeCount()) {
            fprintf(stderr, "[Error] id=%u out of range (nodeCount=%zu)\n", id, idx.nodeCount());
            return 1;
        }
        if (!idx.isNodeAlive(id)) {
            fprintf(stderr, "[Error] id=%u is already tombstoned\n", id);
            return 1;
        }
        idx.remove(id);
        cli_log("[Remove] id=%u marked as tombstone\n", id);
        save_index_dir(idx, idx_dir);
        cli_log("[Save] -> %s/aqindex\n", idx_dir.c_str());
        if (pa.json) printf("{\"ok\":true,\"id\":%u,\"size\":%zu}\n", id, idx.size());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] remove: %s\n", e.what());
        return 1;
    }
}
