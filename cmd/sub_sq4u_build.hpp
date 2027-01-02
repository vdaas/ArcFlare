#pragma once
// cmd/sub_sq4u_build.hpp — arcflare sq4u-build subcommand (D6/B2 stage 2)
#include "cli_common.hpp"
#include <cstdio>
#include <exception>
#include <string>

// Adds the optional SQ4U sidecar to an existing index: loads <idx_dir> (needs the raw store), trains/encodes in
// memory, writes ONLY <out_dir>/mt_sq4u.bin. Nothing else is modified, so <out_dir> may be a directory of symlinks
// to a read-only index.
inline int run_sq4u_build(int argc, char** argv) {
    if (argc < 2 || std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help") {
        const bool is_help =
            (argc >= 2 && (std::string_view(argv[1]) == "-h" || std::string_view(argv[1]) == "--help"));
        fprintf(is_help ? stdout : stderr,
                "Usage: %s <idx_dir> [out_dir=<idx_dir>] [--pca-dim=N]\n"
                "  Writes <out_dir>/mt_sq4u.bin (meta-less global-scale SQ4, opt-in via bench --sq4u=1).\n",
                argv[0]);
        return is_help ? 0 : 1;
    }
    const std::string idx_dir = argv[1];
    std::string out_dir = idx_dir;
    int pca_dim = 0;
    try {
        for (int i = 2; i < argc; ++i) {
            std::string a(argv[i]);
            if (a.rfind("--pca-dim=", 0) == 0) {
                pca_dim = parse_int_arg(a.substr(10), "pca-dim");
            } else if (out_dir == idx_dir) {
                out_dir = a;
            }
        }
        auto idx = ArcFlare::ArcFlareIndex::load(idx_dir + "/aqindex");
        idx.loadMultiTier(idx_dir);
        double t0 = now_sec();
        idx.buildSQ4U(pca_dim);
        fprintf(stderr, "  buildSQ4U done in %.2fs\n", now_sec() - t0);
        idx.saveSQ4U(out_dir);
        fprintf(stderr, "[sq4u-build] wrote %s/mt_sq4u.bin\n", out_dir.c_str());
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] sq4u-build: %s\n", e.what());
        return 1;
    }
    return 0;
}
