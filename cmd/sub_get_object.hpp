#pragma once
// cmd/sub_get_object.hpp — arcflare get-object subcommand
#include "cli_args.hpp"
#include "cli_common.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

inline int run_get_object(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.size() < 2) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out,
                "Usage: %s <idx_dir> <id> [--json] [-q]\n"
                "  Outputs the fp32 vector stored at internal ID <id>.\n"
                "  Default format: comma-separated floats, one line.\n",
                argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    uint32_t id;
    try {
        id = parse_u32_arg(pa.pos[1], "id");
    } catch (const std::exception&) {
        fprintf(stderr, "[Error] invalid id: %s\n", pa.pos[1].c_str());
        return 1;
    }

    const uint16_t* flat = nullptr;
    int D = 0;
    int stride = 0;
    float scale = 1.0f;
    size_t slot = static_cast<size_t>(id);
    size_t node_count = 0;
    bool alive = false;
    std::unique_ptr<ArcFlare::ArcFlareIndex> l_idx;
    std::unique_ptr<ArcFlare::Index> u_idx;

    if (is_unified_index_dir(idx_dir)) {
        u_idx = std::make_unique<ArcFlare::Index>(ArcFlare::Index::load(idx_dir));
        if (u_idx->metric() == ArcFlare::Metric::Hamming) {
            fprintf(stderr, "[Error] get-object supports dense float Unified indexes only\n");
            return 1;
        }
        const auto* d = u_idx->rawDense();
        if (!d || !d->rawFlat()) {
            fprintf(stderr, "[Error] index has no stored dense raw vectors\n");
            return 1;
        }
        D = u_idx->dimension();
        stride = d->dim();
        scale = (u_idx->metric() == ArcFlare::Metric::InnerProduct) ? u_idx->ipMaxNorm() : 1.0f;
        flat = d->rawFlat();
        node_count = d->nodeCount();
        const auto& id2ext = d->idToExternal();
        if (!id2ext.empty()) {
            bool found = false;
            for (size_t s = 0; s < node_count && s < id2ext.size(); ++s) {
                if (id2ext[s] == id && d->isNodeAlive(static_cast<uint32_t>(s))) {
                    slot = s;
                    found = true;
                    break;
                }
            }
            alive = found;
            if (!found) {
                fprintf(stderr, "[Error] id=%u not found or tombstoned\n", id);
                return 1;
            }
        } else {
            alive = (slot < node_count) && d->isNodeAlive(static_cast<uint32_t>(slot));
        }
    } else {
        cli_log("[Load] index from %s...\n", idx_dir.c_str());
        l_idx = std::make_unique<ArcFlare::ArcFlareIndex>(load_index(idx_dir));
        D = l_idx->dim();
        stride = D;
        flat = l_idx->rawFlat();
        node_count = l_idx->nodeCount();
        alive = (slot < node_count) && l_idx->isNodeAlive(static_cast<uint32_t>(slot));
    }

    if (!flat) {
        fprintf(stderr, "[Error] raw_flat_ is empty (index has no stored vectors)\n");
        return 1;
    }
    if (slot >= node_count) {
        fprintf(stderr, "[Error] id=%u out of range (nodeCount=%zu)\n", id, node_count);
        return 1;
    }
    if (!alive) {
        fprintf(stderr, "[Error] id=%u is tombstoned (not alive)\n", id);
        return 1;
    }

    const uint16_t* vec = flat + slot * static_cast<size_t>(stride);
    if (pa.json) {
        printf("{\"id\":%u,\"vector\":[", id);
        for (int j = 0; j < D; ++j) {
            if (j > 0) printf(",");
            printf("%.6f", ArcFlare::fp16_to_float(vec[j]) * scale);
        }
        printf("]}\n");
    } else {
        for (int j = 0; j < D; ++j) printf("%.6f%c", ArcFlare::fp16_to_float(vec[j]) * scale, (j + 1 < D) ? ',' : '\n');
    }

    return 0;
}
