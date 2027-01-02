// cmd/main.cpp — arcflare CLI entry point
#include "cli_args.hpp"
#include "sub_batch_insert.hpp"
#include "sub_bench.hpp"
#include "sub_build.hpp"
#include "sub_completions.hpp"
#include "sub_config.hpp"
#include "sub_get_object.hpp"
#include "sub_hnsw_build.hpp"
#include "sub_info.hpp"
#include "sub_insert.hpp"
#include "sub_remove.hpp"
#include "sub_save.hpp"
#include "sub_search.hpp"
#include "sub_shell.hpp"
#include "sub_sq4u_build.hpp"
#include "sub_unified.hpp"
#include "sub_update.hpp"
#include "sub_upper_build.hpp"
#include <cstdio>
#include <exception>
#include <string>
#include <string_view>
#include <vector>

#ifndef ARCFLARE_VERSION
#define ARCFLARE_VERSION "0.1.0"
#endif

static void usage(FILE* out, const char* prog) {
    fprintf(out,
            "Usage: %s <subcommand> [args...]\n\n"
            "Quick Workflow (Unified Index, no HDF5 required):\n"
            "  create        Build a Unified index from .fvecs/.bvecs/.csv/.jsonl/.h5 or stdin '-'\n"
            "  query         Search k-NN with --vec/--input, optional --filter, and table/csv/json output\n"
            "  attr          Set or remove metadata attributes on a Unified index\n"
            "  verify        Verify on-disk checksums and integrity (Unified or legacy)\n"
            "  export        Export live stored vectors to csv, jsonl, or fvecs\n"
            "  rebalance     Rebuild HNSW graph and re-calibrate quantizer in place\n"
            "  shell         Interactive REPL keeping an index resident in memory\n"
            "  completions   Generate bash, zsh, or fish shell completions\n\n"
            "Core & Legacy Subcommands (100%% backward-compatible):\n"
            "  insert        Insert one vector from file/stdin or --vec\n"
            "  batch-insert  Insert all vectors from file/stdin into a legacy index\n"
            "  search        Search k-NN for one query vector (file/stdin or --vec)\n"
            "  update        Replace a vector by ID\n"
            "  remove        Remove a vector by ID (tombstone)\n"
            "  build         Build multi-tier ADC structures\n"
            "  save          Export index files to another directory\n"
            "  load          Verify and inspect a saved index\n"
            "  get-object    Retrieve a stored vector by ID\n"
            "  info          Show index metadata\n"
            "  config        Show index parameters\n"
            "  bench         Run ANN-Benchmarks recall/QPS evaluation (HDF5)\n"
            "  sq4u-build    Add the optional SQ4U sidecar (mt_sq4u.bin) to an index\n"
            "  hnsw-build    Build a native HNSW graph + upper layers from the stored vectors\n"
            "  upper-build   Build native HNSW upper layers (mt_hnsw_upper.bin) for an index\n\n"
            "Global Flags:\n"
            "  -h, --help      Show help (or '%s help <subcommand>')\n"
            "  -V, --version   Show version\n"
            "  -q, --quiet     Suppress progress logs on stderr\n"
            "  --json          Structured JSON output (where supported)\n"
            "  --format=<fmt>  Output format (table|csv|json|jsonl|fvecs, where supported)\n",
            prog, prog);
}

static int dispatch(std::string_view cmd, int argc, char** argv) {
    if (cmd == "create") return run_create(argc, argv);
    if (cmd == "query") return run_query(argc, argv);
    if (cmd == "attr") return run_attr(argc, argv);
    if (cmd == "verify") return run_verify(argc, argv);
    if (cmd == "export") return run_export(argc, argv);
    if (cmd == "rebalance") return run_rebalance(argc, argv);
    if (cmd == "shell") return run_shell(argc, argv);
    if (cmd == "completions") return run_completions(argc, argv);
    if (cmd == "insert") return run_insert(argc, argv);
    if (cmd == "batch-insert") return run_batch_insert(argc, argv);
    if (cmd == "search") return run_search(argc, argv);
    if (cmd == "update") return run_update(argc, argv);
    if (cmd == "remove") return run_remove(argc, argv);
    if (cmd == "build") return run_build(argc, argv);
    if (cmd == "save") return run_save(argc, argv);
    if (cmd == "load") return run_load(argc, argv);
    if (cmd == "get-object") return run_get_object(argc, argv);
    if (cmd == "info") return run_info(argc, argv);
    if (cmd == "config") return run_config(argc, argv);
    if (cmd == "bench") return run_bench(argc, argv);
    if (cmd == "sq4u-build") return run_sq4u_build(argc, argv);
    if (cmd == "hnsw-build") return run_hnsw_build(argc, argv);
    if (cmd == "upper-build") return run_upper_build(argc, argv);
    return -127;
}

int main(int argc, char** argv) try {
    if (argc < 2) {
        usage(stderr, argv[0]);
        return 1;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") {
        usage(stdout, argv[0]);
        return 0;
    }
    if (cmd == "-V" || cmd == "--version") {
        printf("arcflare %s\n", ARCFLARE_VERSION);
        return 0;
    }
    if (cmd == "help") {
        if (argc < 3) {
            usage(stdout, argv[0]);
            return 0;
        }
        std::string help_flag = "--help";
        char* fake_argv[2] = {argv[2], help_flag.data()};
        const int rc = dispatch(argv[2], 2, fake_argv);
        if (rc == -127) {
            fprintf(stderr, "[Error] Unknown subcommand: %s\n", argv[2]);
            return 1;
        }
        return rc;
    }

    const int rc = dispatch(cmd, argc - 1, argv + 1);
    if (rc != -127) return rc;

    static const std::vector<std::string> kAllCommands = {
        "create",     "query",        "attr",   "verify", "export",     "rebalance",  "shell",       "completions",
        "insert",     "batch-insert", "search", "update", "remove",     "build",      "save",        "load",
        "get-object", "info",         "config", "bench",  "sq4u-build", "hnsw-build", "upper-build", "help",
    };
    fprintf(stderr, "[Error] Unknown subcommand: %s\n", argv[1]);
    const std::string hint = suggest_subcommand(cmd, kAllCommands);
    if (!hint.empty()) {
        fprintf(stderr, "Did you mean '%s'?\n", hint.c_str());
    }
    usage(stderr, argv[0]);
    return 1;
} catch (const std::exception& e) {
    fprintf(stderr, "[Error] %s\n", e.what());
    return 1;
}
