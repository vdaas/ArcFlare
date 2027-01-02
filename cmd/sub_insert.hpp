#pragma once
// cmd/sub_insert.hpp — arcflare insert subcommand (single vector, supports HDF5 / non-HDF5 / --vec)
#include "cli_args.hpp"
#include "cli_common.hpp"
#include "vector_io.hpp"
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

inline int run_insert(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"vec", "dataset"});
    if (pa.help || pa.pos.empty() || (!pa.has_opt("vec") && pa.pos.size() < 2)) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> <file|-> [row=0] [--dataset=train] [--json] [-q]\n"
                "   or: %s <idx_dir> --vec <v1,v2,...> [--json] [-q]\n"
                "  Inserts a single vector into a legacy or Unified ArcFlare index.\n",
                argv[0], argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    try {
        std::vector<float> vec;
        if (pa.has_opt("vec")) {
            vec = parse_inline_vector(pa.get_opt("vec"));
        } else {
            const std::string path = pa.pos[1];
            const int row = pa.pos.size() >= 3 ? parse_int_arg(pa.pos[2], "row") : 0;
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
                throw std::invalid_argument("insert currently supports dense float Unified indexes only");
            }
            if (vec.size() != static_cast<size_t>(idx.dimension())) {
                throw std::invalid_argument("vector dimension " + std::to_string(vec.size()) + " != index dimension " +
                                            std::to_string(idx.dimension()));
            }
            const double t0 = now_sec();
            const uint32_t new_id = idx.insert(vec.data());
            idx.save(idx_dir);
            if (pa.json)
                printf("{\"ok\":true,\"id\":%u,\"size\":%zu}\n", new_id, idx.size());
            else
                cli_log("[Insert] assigned id=%u  (%.3fs)  size=%zu\n", new_id, now_sec() - t0, idx.size());
            return 0;
        }

        cli_log("[Load] index from %s...\n", idx_dir.c_str());
        auto idx = load_index(idx_dir);
        const double t0 = now_sec();
        const uint32_t new_id = idx.insert(vec);
        save_index_dir(idx, idx_dir);
        if (pa.json)
            printf("{\"ok\":true,\"id\":%u,\"size\":%zu}\n", new_id, idx.size());
        else {
            cli_log("[Insert] assigned id=%u  (%.3fs)\n", new_id, now_sec() - t0);
            cli_log("[Save] -> %s/aqindex  size=%zu\n", idx_dir.c_str(), idx.size());
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] insert: %s\n", e.what());
        return 1;
    }
}
