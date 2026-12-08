#pragma once
// cmd/sub_save.hpp — arcflare save subcommand
#include "cli_common.hpp"
#include <cstdio>
#include <filesystem>
#include <string>

inline int run_save(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr,
            "Usage: %s <src_idx_dir> <dst_dir>\n"
            "  Copies all index files from <src_idx_dir> to <dst_dir>.\n",
            argv[0]);
        return 1;
    }

    namespace fs = std::filesystem;
    const std::string src = argv[1];
    const std::string dst = argv[2];

    if (!fs::exists(src)) {
        fprintf(stderr, "[Error] source directory not found: %s\n", src.c_str());
        return 1;
    }

    ensure_dir(dst);

    // Guard against self-copy / nested-copy (fs::equivalent throws if dst doesn't exist).
    if (fs::exists(dst)) {
        std::error_code ec;
        if (fs::equivalent(src, dst, ec) && !ec) {
            fprintf(stderr, "[Error] src and dst are the same path\n");
            return 1;
        }
    }

    fprintf(stderr, "[Save] copying %s -> %s\n", src.c_str(), dst.c_str());
    try {
        fs::copy(src, dst,
                 fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    } catch (const fs::filesystem_error& e) {
        fprintf(stderr, "[Error] copy failed: %s\n", e.what());
        return 1;
    }

    int count = 0;
    for (const auto& e : fs::directory_iterator(dst))
        if (fs::is_regular_file(e)) ++count;
    fprintf(stderr, "[Save] done  %d file(s) copied\n", count);
    return 0;
}
