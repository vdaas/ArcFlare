#pragma once
// cmd/sub_search.hpp — arcflare search subcommand (single query, legacy HDF5 + non-HDF5 + inline --vec)
#include "cli_args.hpp"
#include "cli_common.hpp"
#include "vector_io.hpp"
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

inline int run_search(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv, {"k", "ef", "beam-mode", "vec", "row", "input", "i", "dataset"});
    if (pa.help || pa.pos.empty() ||
        (!pa.has_opt("vec") && !pa.has_opt("input") && !pa.has_opt("i") && pa.pos.size() < 2u)) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> <file|-> [row=0] [k=10] [ef=60] [beam_mode=auto]\n"
                "   or: %s <idx_dir> --vec <v1,v2,...> [-k 10] [--ef=60] [--beam-mode=auto] [--json] [-q]\n"
                "  Supports .h5/.hdf5 (when built with HDF5), .fvecs, .bvecs, .csv, .jsonl, and stdin '-'.\n"
                "  Default stdout: id,dist (one result per line, ascending distance).\n",
                argv[0], argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    std::string input_path = pa.has_opt("input") ? pa.get_opt("input") : pa.get_opt("i");
    int row = 0;
    int k = 10;
    int ef = 60;
    std::string beam_mode_str = pa.get_opt("beam-mode", "auto");
    const std::string dataset = pa.get_opt("dataset", "test");
    const std::string fmt = pa.effective_format("csv");
    if (fmt != "csv" && fmt != "json") {
        fprintf(stderr, "[Error] unsupported format '%s' (expected csv|json)\n", fmt.c_str());
        return 1;
    }

    try {
        if (pa.has_opt("vec")) {
            if (pa.has_opt("k")) k = parse_int_arg(pa.get_opt("k"), "k");
            if (pa.has_opt("ef")) ef = parse_int_arg(pa.get_opt("ef"), "ef");
        } else {
            size_t pi = 1;
            if (input_path.empty() && pi < pa.pos.size()) input_path = pa.pos[pi++];
            if (pa.has_opt("row"))
                row = parse_int_arg(pa.get_opt("row"), "row");
            else if (pi < pa.pos.size())
                row = parse_int_arg(pa.pos[pi++], "row");
            if (pa.has_opt("k"))
                k = parse_int_arg(pa.get_opt("k"), "k");
            else if (pi < pa.pos.size())
                k = parse_int_arg(pa.pos[pi++], "k");
            if (pa.has_opt("ef"))
                ef = parse_int_arg(pa.get_opt("ef"), "ef");
            else if (pi < pa.pos.size())
                ef = parse_int_arg(pa.pos[pi++], "ef");
            if (!pa.has_opt("beam-mode") && pi < pa.pos.size()) beam_mode_str = pa.pos[pi++];
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] invalid argument: %s\n", e.what());
        return 1;
    }
    if (k <= 0) {
        fprintf(stderr, "[Error] k must be > 0\n");
        return 1;
    }

    try {
        std::vector<float> query;
        if (pa.has_opt("vec")) {
            query = parse_inline_vector(pa.get_opt("vec"));
        } else {
            cli_log("[Load] %s[%d] from %s...\n", dataset.c_str(), row, input_path.c_str());
            FloatMatrix test_ds = load_vectors(input_path, "auto", dataset);
            if (row < 0 || row >= test_ds.n_rows) {
                fprintf(stderr, "[Error] row %d out of range [0, %d)\n", row, test_ds.n_rows);
                return 1;
            }
            query.assign(test_ds.row(row), test_ds.row(row) + test_ds.n_cols);
        }

        if (is_unified_index_dir(idx_dir)) {
            ArcFlare::Index idx = ArcFlare::Index::load(idx_dir);
            if (idx.metric() == ArcFlare::Metric::Hamming) {
                throw std::invalid_argument("search does not support binary Hamming indexes; use 'arcflare query'");
            }
            if (query.size() != static_cast<size_t>(idx.dimension())) {
                throw std::invalid_argument("query dimension " + std::to_string(query.size()) + " != index dimension " +
                                            std::to_string(idx.dimension()));
            }
            ArcFlare::SearchConfig sc;
            sc.k = k;
            if (ef > 0) sc.ef = ef;
            const double t0 = now_us();
            auto results = idx.search(query.data(), sc);
            const double elapsed_us = now_us() - t0;
            if (fmt == "json") {
                printf("{\"elapsed_us\":%.2f,\"results\":[", elapsed_us);
                for (size_t i = 0; i < results.size(); ++i) {
                    if (i > 0) printf(",");
                    printf("{\"id\":%u,\"distance\":%.6f}", results[i].id, results[i].distance);
                }
                printf("]}\n");
            } else {
                for (const auto& r : results) printf("%u,%.6f\n", r.id, r.distance);
            }
            return 0;
        }

        cli_log("[Load] index from %s...\n", idx_dir.c_str());
        auto idx = load_index(idx_dir);

        ArcFlare::SearchParameters params;
        params.k = k;
        if (ef > 0) params.ef = ef;
        params.beam_mode = parse_beam_mode(beam_mode_str);

        const double t0 = now_us();
        ArcFlare::SearchContext ctx;
        auto results = idx.search(query, params, ctx);
        const double elapsed_us = now_us() - t0;

        cli_log("[Search] k=%d  ef=%d  beam=%s  %.1fus\n", k, ef, beam_mode_str.c_str(), elapsed_us);

        if (fmt == "json") {
            printf("{\"elapsed_us\":%.2f,\"results\":[", elapsed_us);
            for (size_t i = 0; i < results.size(); ++i) {
                if (i > 0) printf(",");
                printf("{\"id\":%u,\"distance\":%.6f}", results[i].id, results[i].distance);
            }
            printf("]}\n");
        } else {
            for (const auto& r : results) printf("%u,%.6f\n", r.id, r.distance);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] search: %s\n", e.what());
        return 1;
    }
}
