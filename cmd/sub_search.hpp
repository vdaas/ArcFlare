#pragma once
// cmd/sub_search.hpp — arcflare search subcommand (single query)
#include "cli_common.hpp"
#include "hdf5_io.hpp"
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

inline int run_search(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr,
            "Usage: %s <idx_dir> <hdf5> <row>"
            " [k=10] [n_probe=16] [ef=60] [beam_mode=auto]\n"
            "  Searches k-NN for test[<row>] from HDF5.\n"
            "  Outputs: id,dist (one result per line, ascending distance)\n",
            argv[0]);
        return 1;
    }

    const char* idx_dir   = argv[1];
    const char* hdf5_path = argv[2];
    int   row             = 0;
    int   k               = 10;
    int   n_probe         = 16;
    int   ef              = 60;
    std::string beam_mode_str = (argc > 7) ? argv[7] : "auto";
    try {
        row     = parse_int_arg(argv[3], "row");
        if (argc > 4) k       = parse_int_arg(argv[4], "k");
        if (argc > 5) n_probe = parse_int_arg(argv[5], "n_probe");
        if (argc > 6) ef      = parse_int_arg(argv[6], "ef");
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }
    if (k <= 0) {
        fprintf(stderr, "[Error] k must be > 0\n");
        return 1;
    }

    fprintf(stderr, "[Load] index from %s...\n", idx_dir);
    auto idx = load_index(idx_dir);

    fprintf(stderr, "[Load] HDF5 test[%d] from %s...\n", row, hdf5_path);
    H5FloatDataset test_ds = h5_read_float(hdf5_path, "test");
    if (row < 0 || row >= test_ds.n_rows) {
        fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, test_ds.n_rows);
        return 1;
    }

    ArcFlare::SearchParameters params;
    params.k = k;
    if (n_probe > 0) params.n_probe = n_probe;
    if (ef > 0)      params.ef      = ef;
    if      (beam_mode_str == "fp16") params.beam_mode = ArcFlare::BeamMode::FP16;
    else if (beam_mode_str == "sq4u") params.beam_mode = ArcFlare::BeamMode::SQ4U;
    // else: Auto (default)

    const int D = test_ds.n_cols;
    std::vector<float> query(test_ds.row(row), test_ds.row(row) + D);

    const double t0 = now_us();
    ArcFlare::SearchContext ctx;
    auto results = idx.search(query, params, ctx);
    const double elapsed_us = now_us() - t0;

    fprintf(stderr, "[Search] k=%d  n_probe=%d  ef=%d  beam=%s  %.1fus\n",
            k, n_probe, ef, beam_mode_str.c_str(), elapsed_us);

    // stdout: id,dist (one per line, ascending distance)
    for (const auto& r : results)
        printf("%u,%.6f\n", r.id, r.distance);

    return 0;
}
