#pragma once
// cmd/sub_save.hpp — arcflare save subcommand
#include "cli_args.hpp"
#include "cli_common.hpp"
#include <cstdio>
#include <filesystem>
#include <string>

inline int run_save(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.size() < 2) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <src_idx_dir> <dst_dir> [--json] [-q]\n"
                "  Copies all index files from <src_idx_dir> to <dst_dir>.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    namespace fs = std::filesystem;
    const std::string src = pa.pos[0];
    const std::string dst = pa.pos[1];

    if (!fs::exists(src)) {
        fprintf(stderr, "[Error] source directory not found: %s\n", src.c_str());
        return 1;
    }

    ensure_dir(dst);

    if (fs::exists(dst)) {
        std::error_code ec;
        if (fs::equivalent(src, dst, ec) && !ec) {
            fprintf(stderr, "[Error] src and dst are the same path\n");
            return 1;
        }
    }

    cli_log("[Save] copying %s -> %s\n", src.c_str(), dst.c_str());
    try {
        fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    } catch (const fs::filesystem_error& e) {
        fprintf(stderr, "[Error] copy failed: %s\n", e.what());
        return 1;
    }

    int count = 0;
    for (const auto& e : fs::directory_iterator(dst))
        if (fs::is_regular_file(e)) ++count;
    if (pa.json) {
        printf("{\"ok\":true,\"src\":\"%s\",\"dst\":\"%s\",\"files\":%d}\n", json_escape(src).c_str(),
               json_escape(dst).c_str(), count);
    } else {
        cli_log("[Save] done  %d file(s) copied\n", count);
    }
    return 0;
}
