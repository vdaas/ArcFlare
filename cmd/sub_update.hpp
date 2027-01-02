#pragma once
// cmd/sub_update.hpp — arcflare update subcommand (supports HDF5 / non-HDF5 / --vec)
#include "cli_args.hpp"
#include "cli_common.hpp"
#include "vector_io.hpp"
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

inline int run_update(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"vec", "dataset"});
    if (pa.help || pa.pos.size() < 2 || (!pa.has_opt("vec") && pa.pos.size() < 4)) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> <id> <file|-> <row> [--dataset=train] [--json] [-q]\n"
                "   or: %s <idx_dir> <id> --vec <v1,v2,...> [--json] [-q]\n"
                "  Replaces vector <id> in a legacy or Unified index.\n",
                argv[0], argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    try {
        const uint32_t old_id = parse_u32_arg(pa.pos[1], "id");
        std::vector<float> vec;
        if (pa.has_opt("vec")) {
            vec = parse_inline_vector(pa.get_opt("vec"));
        } else {
            const std::string path = pa.pos[2];
            const int row = parse_int_arg(pa.pos[3], "row");
            const std::string ds = pa.get_opt("dataset", "train");
            cli_log("[Load] %s[%d] from %s...\n", ds.c_str(), row, path.c_str());
            FloatMatrix train = load_vectors(path, "auto", ds);
            if (row < 0 || row >= train.n_rows) {
                fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, train.n_rows);
                return 1;
            }
            vec.assign(train.row(row), train.row(row) + train.n_cols);
        }

        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            if (idx.metric() == ArcFlare::Metric::Hamming) {
                throw std::invalid_argument("update currently supports dense float Unified indexes only");
            }
            if (vec.size() != static_cast<size_t>(idx.dimension())) {
                throw std::invalid_argument("vector dimension " + std::to_string(vec.size()) + " != index dimension " +
                                            std::to_string(idx.dimension()));
            }
            if (!idx.update(old_id, vec.data())) {
                fprintf(stderr, "[Error] update: invalid or removed id=%u\n", old_id);
                return 1;
            }
            idx.save(idx_dir);
            if (pa.json)
                printf("{\"ok\":true,\"id\":%u,\"size\":%zu}\n", old_id, idx.size());
            else
                cli_log("[Update] id=%u  size=%zu\n", old_id, idx.size());
            return 0;
        }

        cli_log("[Load] index from %s...\n", idx_dir.c_str());
        auto idx = load_index(idx_dir);
        if (static_cast<size_t>(old_id) >= idx.nodeCount()) {
            fprintf(stderr, "[Error] id=%u out of range (nodeCount=%zu)\n", old_id, idx.nodeCount());
            return 1;
        }
        if (!idx.isNodeAlive(old_id)) {
            fprintf(stderr, "[Error] id=%u is already tombstoned\n", old_id);
            return 1;
        }
        if (vec.size() != static_cast<size_t>(idx.dim())) {
            fprintf(stderr, "[Error] vector dimension %zu != index dimension %d\n", vec.size(), idx.dim());
            return 1;
        }
        idx.remove(old_id);
        cli_log("[Remove] id=%u\n", old_id);
        const double t0 = now_sec();
        const uint32_t new_id = idx.insert(vec);
        cli_log("[Insert] new_id=%u  (%.3fs)\n", new_id, now_sec() - t0);
        save_index_dir(idx, idx_dir);
        cli_log("[Save] -> %s/aqindex  size=%zu\n", idx_dir.c_str(), idx.size());
        if (pa.json) printf("{\"ok\":true,\"old_id\":%u,\"new_id\":%u,\"size\":%zu}\n", old_id, new_id, idx.size());
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] update: %s\n", e.what());
        return 1;
    }
}
