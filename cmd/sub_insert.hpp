#pragma once
// cmd/sub_insert.hpp — arcflare insert subcommand (single vector)
#include "common.hpp"
#include <cstdio>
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

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    const int   row       = std::stoi(argv[3]);

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = ArcFlare::ArcFlareIndex::load(std::string(idx_dir) + "/aqindex");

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

    const std::string graph_path = std::string(idx_dir) + "/aqindex";
    idx.save(graph_path);
    fprintf(stderr, "[Save] -> %s  size=%zu\n", graph_path.c_str(), idx.size());
    return 0;
}
