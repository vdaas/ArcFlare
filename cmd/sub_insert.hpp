#pragma once
// cmd/sub_insert.hpp — arcflare insert subcommand (single vector)
#include "cli_common.hpp"
#include "hdf5_io.hpp"
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

inline int run_insert(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
                "Usage: %s <idx_dir> <hdf5> <row>\n"
                "  Loads existing index from <idx_dir>/aqindex,\n"
                "  inserts train[<row>] from HDF5, saves graph.\n",
                argv[0]);
        return 1;
    }

    const char* idx_dir = argv[1];
    const char* hdf5_path = argv[2];
    int row = 0;
    try {
        row = parse_int_arg(argv[3], "row");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    fprintf(stderr, "[Load] HDF5 train[%d] from %s...\n", row, hdf5_path);
    H5FloatDataset train = h5_read_float(hdf5_path, "train");
    if (row < 0 || row >= train.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, train.n_rows);
        return 1;
    }

    std::vector<float> vec(train.row(row), train.row(row) + train.n_cols);
    const double t0 = now_sec();
    const uint32_t new_id = idx.insert(vec);
    fprintf(stderr, "[Insert] assigned id=%u  (%.3fs)\n", new_id, now_sec() - t0);

    save_index_dir(idx, idx_dir);
    fprintf(stderr, "[Save] -> %s/aqindex  size=%zu\n", idx_dir, idx.size());
    return 0;
}
