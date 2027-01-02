#pragma once
// cmd/sub_shell.hpp — Interactive REPL keeping an ArcFlare index resident in memory.
#include "cli_args.hpp"
#include "cli_common.hpp"
#include "vector_io.hpp"
#include "arcflare/ArcFlare.hpp"
#include <cstdio>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifdef __unix__
#include <unistd.h>
#endif

namespace cli_shell {

inline std::vector<std::string> split_tokens(const std::string& line) {
    std::vector<std::string> out;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i >= line.size()) break;
        if (line[i] == '"' || line[i] == '\'') {
            const char q = line[i++];
            std::string tok;
            while (i < line.size() && line[i] != q) {
                if (line[i] == '\\' && i + 1 < line.size()) ++i;
                tok.push_back(line[i++]);
            }
            if (i < line.size()) ++i;
            out.push_back(std::move(tok));
        } else {
            const size_t start = i;
            while (i < line.size() && !std::isspace(static_cast<unsigned char>(line[i]))) ++i;
            out.emplace_back(line.substr(start, i - start));
        }
    }
    return out;
}

inline void print_shell_help() {
    printf("Commands:\n"
           "  info                               Show index metadata\n"
           "  query <v1,v2,...> [k=5] [ef=64] [filter_expr]\n"
           "  insert <v1,v2,...>                 Insert vector (dense)\n"
           "  remove <id>                        Tombstone vector by ID\n"
           "  attr <id> <field> <value>          Set metadata attribute (Unified only)\n"
           "  flush                              Consolidate & save to index dir\n"
           "  rebalance                          Rebuild graph & quantizer (Unified only)\n"
           "  save [dir]                         Save index to dir (default: loaded dir)\n"
           "  help                               Show this help\n"
           "  quit | exit                        Exit shell\n");
}

} // namespace cli_shell

inline int run_shell(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(
            out,
            "Usage: %s <idx_dir>\n"
            "  Interactive REPL keeping an ArcFlare index loaded in memory (supports Unified and legacy indexes).\n",
            argv[0]);
        return pa.help ? 0 : 1;
    }

    const std::string idx_dir = pa.pos[0];
    bool is_tty = false;
#ifdef __unix__
    is_tty = (::isatty(fileno(stdin)) != 0);
#endif

    try {
        const bool unified = is_unified_index_dir(idx_dir);
        if (!unified && !is_legacy_index_dir(idx_dir)) {
            throw std::runtime_error("no ArcFlare index found in " + idx_dir);
        }

        std::unique_ptr<ArcFlare::Index> u_idx;
        std::unique_ptr<ArcFlare::ArcFlareIndex> l_idx;
        if (unified) {
            u_idx = std::make_unique<ArcFlare::Index>(ArcFlare::Index::load(idx_dir));
            cli_log("Loaded unified index %s (N=%zu, D=%d, metric=%s). Type 'help' or 'quit'.\n", idx_dir.c_str(),
                    u_idx->size(), u_idx->dimension(), metric_name_unified(u_idx->metric()));
        } else {
            l_idx = std::make_unique<ArcFlare::ArcFlareIndex>(load_index(idx_dir));
            cli_log("Loaded legacy index %s (N=%zu, D=%d). Type 'help' or 'quit'.\n", idx_dir.c_str(), l_idx->size(),
                    l_idx->dim());
        }

        std::string line;
        while (true) {
            if (is_tty) {
                fprintf(stdout, "arcflare> ");
                fflush(stdout);
            }
            if (!std::getline(std::cin, line)) break;
            auto tok = cli_shell::split_tokens(line);
            if (tok.empty() || tok[0][0] == '#') continue;
            const std::string& cmd = tok[0];
            try {
                if (cmd == "quit" || cmd == "exit") {
                    break;
                } else if (cmd == "help" || cmd == "?") {
                    cli_shell::print_shell_help();
                } else if (cmd == "info") {
                    if (u_idx) {
                        printf("format=unified  N=%zu  D=%d  metric=%s  quant=%s\n", u_idx->size(), u_idx->dimension(),
                               metric_name_unified(u_idx->metric()), quant_name_unified(u_idx->resolvedQuantization()));
                    } else {
                        printf("format=legacy  N=%zu  D=%d  multi_tier=%s\n", l_idx->size(), l_idx->dim(),
                               l_idx->hasMultiTier() ? "yes" : "no");
                    }
                } else if (cmd == "query") {
                    if (tok.size() < 2) throw std::invalid_argument("usage: query <v1,v2,...> [k=5] [ef=64] [filter]");
                    auto qv = parse_inline_vector(tok[1]);
                    const int k = tok.size() >= 3 ? parse_int_arg(tok[2], "k") : 5;
                    const int ef = tok.size() >= 4 ? parse_int_arg(tok[3], "ef") : 64;
                    if (k <= 0) throw std::invalid_argument("k must be > 0");
                    const double t0 = now_us();
                    std::vector<ArcFlare::SearchResult> res;
                    if (u_idx) {
                        if (u_idx->metric() == ArcFlare::Metric::Hamming) {
                            throw std::invalid_argument("shell query supports dense float Unified indexes only");
                        }
                        if (qv.size() != static_cast<size_t>(u_idx->dimension())) {
                            throw std::invalid_argument("query dimension " + std::to_string(qv.size()) +
                                                        " != index dimension " + std::to_string(u_idx->dimension()));
                        }
                        ArcFlare::SearchConfig sc;
                        sc.k = k;
                        sc.ef = ef;
                        if (tok.size() >= 5)
                            res = u_idx->search(qv.data(), parse_filter_expr(tok[4]), sc);
                        else
                            res = u_idx->search(qv.data(), sc);
                    } else {
                        if (qv.size() != static_cast<size_t>(l_idx->dim())) {
                            throw std::invalid_argument("query dimension " + std::to_string(qv.size()) +
                                                        " != index dimension " + std::to_string(l_idx->dim()));
                        }
                        ArcFlare::SearchParameters sp;
                        sp.k = k;
                        sp.ef = ef;
                        ArcFlare::SearchContext ctx;
                        res = l_idx->search(qv, sp, ctx);
                    }
                    const double dt = now_us() - t0;
                    for (const auto& r : res) printf("%u,%.6f\n", r.id, r.distance);
                    cli_log("(%.1fus)\n", dt);
                } else if (cmd == "insert") {
                    if (tok.size() < 2) throw std::invalid_argument("usage: insert <v1,v2,...>");
                    auto v = parse_inline_vector(tok[1]);
                    uint32_t id = 0;
                    if (u_idx) {
                        if (u_idx->metric() == ArcFlare::Metric::Hamming) {
                            throw std::invalid_argument("shell insert supports dense float Unified indexes only");
                        }
                        if (v.size() != static_cast<size_t>(u_idx->dimension())) {
                            throw std::invalid_argument("vector dimension " + std::to_string(v.size()) +
                                                        " != index dimension " + std::to_string(u_idx->dimension()));
                        }
                        id = u_idx->insert(v.data());
                    } else {
                        if (v.size() != static_cast<size_t>(l_idx->dim())) {
                            throw std::invalid_argument("vector dimension " + std::to_string(v.size()) +
                                                        " != index dimension " + std::to_string(l_idx->dim()));
                        }
                        id = l_idx->insert(v);
                    }
                    printf("id=%u\n", id);
                } else if (cmd == "remove") {
                    if (tok.size() < 2) throw std::invalid_argument("usage: remove <id>");
                    const uint32_t id = parse_u32_arg(tok[1], "id");
                    if (u_idx) {
                        if (!u_idx->remove(id)) throw std::invalid_argument("invalid or already removed id");
                    } else {
                        if (static_cast<size_t>(id) >= l_idx->nodeCount() || !l_idx->isNodeAlive(id)) {
                            throw std::invalid_argument("invalid or already removed id");
                        }
                        l_idx->remove(id);
                    }
                    printf("removed=%u\n", id);
                } else if (cmd == "attr") {
                    if (!u_idx) throw std::invalid_argument("attr requires a Unified index");
                    if (tok.size() < 4) throw std::invalid_argument("usage: attr <id> <field> <value>");
                    const uint32_t id = parse_u32_arg(tok[1], "id");
                    const std::string& field = tok[2];
                    const std::string& raw = tok[3];
                    bool done = false;
                    try {
                        size_t used = 0;
                        int64_t iv = std::stoll(raw, &used);
                        if (used == raw.size()) {
                            u_idx->setAttrInt(id, field, iv);
                            done = true;
                        }
                    } catch (...) {
                    }
                    if (!done) {
                        char* end = nullptr;
                        double dv = std::strtod(raw.c_str(), &end);
                        if (!raw.empty() && end == raw.c_str() + raw.size() && std::isfinite(dv))
                            u_idx->setAttrDouble(id, field, dv);
                        else
                            u_idx->setAttrString(id, field, raw);
                    }
                    printf("ok\n");
                } else if (cmd == "flush" || cmd == "save") {
                    const std::string dst = (cmd == "save" && tok.size() >= 2) ? tok[1] : idx_dir;
                    ensure_dir(dst);
                    if (u_idx) {
                        if (cmd == "flush") u_idx->flush();
                        u_idx->save(dst);
                    } else {
                        save_index_dir(*l_idx, dst);
                    }
                    printf("saved=%s\n", dst.c_str());
                } else if (cmd == "rebalance") {
                    if (!u_idx) throw std::invalid_argument("rebalance requires a Unified index");
                    u_idx->rebalance();
                    printf("ok\n");
                } else {
                    fprintf(stderr, "[Error] unknown shell command '%s' (type 'help')\n", cmd.c_str());
                }
            } catch (const std::exception& e) {
                fprintf(stderr, "[Error] %s\n", e.what());
            }
            fflush(stdout);
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "[Error] shell: %s\n", e.what());
        return 1;
    }
}
