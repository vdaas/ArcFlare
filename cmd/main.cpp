// cmd/main.cpp — arcflare CLI entry point
#include "sub_batch_insert.hpp"
#include "sub_bench.hpp"
#include "sub_build.hpp"
#include "sub_config.hpp"
#include "sub_get_object.hpp"
#include "sub_hnsw_build.hpp"
#include "sub_info.hpp"
#include "sub_insert.hpp"
#include "sub_remove.hpp"
#include "sub_save.hpp"
#include "sub_sq4u_build.hpp"
#include "sub_upper_build.hpp"
#include "sub_search.hpp"
#include "sub_update.hpp"
#include <cstdio>
#include <exception>
#include <string_view>

static void usage(const char* prog) {
    fprintf(stderr,
            "Usage: %s <subcommand> [args...]\n\n"
            "Subcommands:\n"
            "  insert        Insert one vector from HDF5 into an index\n"
            "  batch-insert  Insert all train vectors from HDF5 into an index\n"
            "  search        Search k-NN for one query vector from HDF5\n"
            "  update        Replace a vector by ID with an HDF5 row\n"
            "  remove        Remove a vector by ID\n"
            "  build         Build multi-tier ADC structures\n"
            "  save          Export index files to another directory\n"
            "  load          Verify and inspect a saved index\n"
            "  get-object    Retrieve a stored vector by ID\n"
            "  info          Show index metadata\n"
            "  config        Show index parameters\n"
            "  bench         Run ANN-Benchmarks recall/QPS evaluation\n"
            "  sq4u-build    Add the optional SQ4U sidecar (mt_sq4u.bin) to an index\n"
            "  hnsw-build    Build a native HNSW graph + upper layers from the stored vectors\n"
            "  upper-build   Build native HNSW upper layers (mt_hnsw_upper.bin) for an index\n"
            "\nRun '%s <subcommand>' with no args for per-command usage.\n",
            prog, prog);
}

int main(int argc, char** argv) try {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    const std::string_view cmd = argv[1];
    if (cmd == "insert") return run_insert(argc - 1, argv + 1);
    if (cmd == "batch-insert") return run_batch_insert(argc - 1, argv + 1);
    if (cmd == "search") return run_search(argc - 1, argv + 1);
    if (cmd == "update") return run_update(argc - 1, argv + 1);
    if (cmd == "remove") return run_remove(argc - 1, argv + 1);
    if (cmd == "build") return run_build(argc - 1, argv + 1);
    if (cmd == "save") return run_save(argc - 1, argv + 1);
    if (cmd == "load") return run_load(argc - 1, argv + 1);
    if (cmd == "get-object") return run_get_object(argc - 1, argv + 1);
    if (cmd == "info") return run_info(argc - 1, argv + 1);
    if (cmd == "config") return run_config(argc - 1, argv + 1);
    if (cmd == "bench") return run_bench(argc - 1, argv + 1);
    if (cmd == "sq4u-build") return run_sq4u_build(argc - 1, argv + 1);
    if (cmd == "hnsw-build") return run_hnsw_build(argc - 1, argv + 1);
    if (cmd == "upper-build") return run_upper_build(argc - 1, argv + 1);
    fprintf(stderr, "[Error] Unknown subcommand: %s\n", argv[1]);
    usage(argv[0]);
    return 1;
} catch (const std::exception& e) {
    fprintf(stderr, "[Error] %s\n", e.what());
    return 1;
}
