#pragma once
// cmd/sub_update.hpp — arcflare update subcommand
#include "common.hpp"
#include <cstdio>
#include <string>
#include <vector>

inline int run_update(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <id> <hdf5> <row>\n"
            "  Removes vector <id> and inserts train[<row>] from HDF5.\n"
            "  Returns the new ID on success.\n"
            "  Note: internal IDs change after 'arcflare build'.\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[3];
    uint32_t    old_id    = 0;
    int         row       = 0;
    try {
        old_id = (uint32_t)std::stoul(argv[2]);
        row    = std::stoi(argv[4]);
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    if (old_id >= (uint32_t)idx.size()) {
        fprintf(stderr, "[Error] id=%u out of range (size=%zu)\n", old_id, idx.size());
        return 1;
    }

    fprintf(stderr, "[Load] HDF5 train[%d] from %s...\n", row, hdf5_path);

    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    if (row < 0 || row >= train.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, train.n_rows);
        return 1;
    }

    // NOTE: ArcFlareIndex has no isTombstone() public API; double-tombstone guard skipped.
    idx.remove(old_id);
    fprintf(stderr, "[Remove] id=%u\n", old_id);

    const float* row_ptr = train.row(row);
    std::vector<float> vec(row_ptr, row_ptr + train.n_cols);
    const double t0 = now_sec();
    const uint32_t new_id = idx.insert(vec);
    fprintf(stderr, "[Insert] new_id=%u  (%.3fs)\n", new_id, now_sec() - t0);

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    idx.save(graph_path);
    fprintf(stderr, "[Save] -> %s  size=%zu\n", graph_path.c_str(), idx.size());
    return 0;
}
