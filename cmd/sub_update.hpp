#pragma once
// cmd/sub_update.hpp — arcflare update subcommand
#include "cli_common.hpp"
#include "hdf5_io.hpp"
#include <cstdio>
#include <exception>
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
        old_id = parse_u32_arg(argv[2], "id");
        row    = parse_int_arg(argv[4], "row");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    if (old_id >= (uint32_t)idx.nodeCount()) {
        fprintf(stderr, "[Error] id=%u out of range (nodeCount=%zu)\n", old_id, idx.nodeCount());
        return 1;
    }
    if (!idx.isNodeAlive(old_id)) {
        fprintf(stderr, "[Error] id=%u is already tombstoned\n", old_id);
        return 1;
    }

    fprintf(stderr, "[Load] HDF5 train[%d] from %s...\n", row, hdf5_path);

    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    if (row < 0 || row >= train.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, train.n_rows);
        return 1;
    }

    idx.remove(old_id);
    fprintf(stderr, "[Remove] id=%u\n", old_id);

    const float* row_ptr = train.row(row);
    std::vector<float> vec(row_ptr, row_ptr + train.n_cols);
    const double t0 = now_sec();
    const uint32_t new_id = idx.insert(vec);
    fprintf(stderr, "[Insert] new_id=%u  (%.3fs)\n", new_id, now_sec() - t0);

    save_index_dir(idx, idx_dir);
    fprintf(stderr, "[Save] -> %s/aqindex  size=%zu\n", idx_dir, idx.size());
    return 0;
}
