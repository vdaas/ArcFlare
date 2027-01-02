#pragma once
// cmd/sub_completions.hpp — Generate bash / zsh / fish shell completion scripts.
#include "cli_args.hpp"
#include <cstdio>
#include <string>

inline int run_completions(int argc, char** argv) {
    auto pa = parse_cli_args(argc, argv);
    if (pa.help || pa.pos.empty()) {
        FILE* out = pa.help ? stdout : stderr;
        fprintf(out, "Usage: %s <bash|zsh|fish>\n  Prints a shell completion script to stdout.\n", argv[0]);
        return pa.help ? 0 : 1;
    }
    const std::string& sh = pa.pos[0];
    if (sh == "bash") {
        printf(R"(_arcflare_completions() {
    local cur prev words cword
    _init_completion || return
    local cmds="create query attr verify export rebalance shell completions insert batch-insert search update remove build save load get-object info config bench sq4u-build hnsw-build upper-build help"
    if [[ ${cword} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "${cmds} --help --version" -- "${cur}") )
        return
    fi
    case "${words[1]}" in
        completions)
            COMPREPLY=( $(compgen -W "bash zsh fish" -- "${cur}") )
            ;;
        create)
            COMPREPLY=( $(compgen -W "-i --input --metric= --m= --efc= --quant= --reorder= --threads= --dataset= --input-format= --dim= --json --quiet --help" -- "${cur}") )
            ;;
        query)
            COMPREPLY=( $(compgen -W "--vec --input --row= -k --ef= --filter --format= --json --quiet --help" -- "${cur}") )
            ;;
        export)
            COMPREPLY=( $(compgen -W "--output --format= --quiet --help" -- "${cur}") )
            ;;
        *)
            COMPREPLY=( $(compgen -W "--help --json --quiet --format=" -- "${cur}") )
            ;;
    esac
}
complete -F _arcflare_completions arcflare
)");
        return 0;
    }
    if (sh == "zsh") {
        printf(R"(#compdef arcflare
_arcflare() {
    local -a commands
    commands=(
        'create:Create a Unified ArcFlare index from vector files'
        'query:Query an index with optional boolean filter expression'
        'attr:Set or remove metadata attributes'
        'verify:Verify on-disk index checksums and integrity'
        'export:Export stored vectors to csv, jsonl, or fvecs'
        'rebalance:Rebuild HNSW graph and quantizer'
        'shell:Interactive REPL keeping an index loaded'
        'completions:Generate shell completion scripts'
        'batch-insert:Batch-insert train vectors into legacy index'
        'insert:Insert one vector into legacy index'
        'build:Build multi-tier ADC structures'
        'search:Search k-NN for a query vector'
        'update:Replace a vector by ID'
        'remove:Remove a vector by ID'
        'save:Copy index files to another directory'
        'load:Verify and inspect a saved index'
        'get-object:Retrieve a stored vector by ID'
        'info:Show index metadata'
        'config:Show index parameters'
        'bench:Run ANN-Benchmarks recall/QPS evaluation'
        'sq4u-build:Build optional SQ4U sidecar'
        'hnsw-build:Build native HNSW graph'
        'upper-build:Build native HNSW upper layers'
        'help:Show help for a subcommand'
    )
    if (( CURRENT == 2 )); then
        _describe 'command' commands
    elif [[ $words[2] == completions ]]; then
        _values 'shell' bash zsh fish
    else
        _files
    fi
}
_arcflare "$@"
)");
        return 0;
    }
    if (sh == "fish") {
        printf(R"(complete -c arcflare -f
for cmd in create query attr verify export rebalance shell completions insert batch-insert search update remove build save load get-object info config bench sq4u-build hnsw-build upper-build help
    complete -c arcflare -n '__fish_use_subcommand' -a $cmd
end
complete -c arcflare -n '__fish_seen_subcommand_from completions' -a 'bash zsh fish'
complete -c arcflare -l help -s h -d 'Show help'
complete -c arcflare -l version -s V -d 'Show version'
complete -c arcflare -l json -d 'Output JSON'
complete -c arcflare -l quiet -s q -d 'Suppress stderr logs'
complete -c arcflare -n '__fish_seen_subcommand_from create' -l input -r -d 'Input vector file or -'
complete -c arcflare -n '__fish_seen_subcommand_from create' -l metric -r -a 'l2 cosine ip hamming'
complete -c arcflare -n '__fish_seen_subcommand_from create' -l quant -r -a 'auto sq4u perdim-sq8 fp16 rabitq-fs'
complete -c arcflare -n '__fish_seen_subcommand_from query' -l vec -r -d 'Inline query vector'
complete -c arcflare -n '__fish_seen_subcommand_from query' -l filter -r -d 'Filter expression'
complete -c arcflare -n '__fish_seen_subcommand_from query' -l format -r -a 'table csv json'
)");
        return 0;
    }
    fprintf(stderr, "[Error] unsupported shell '%s' (expected bash|zsh|fish)\n", sh.c_str());
    return 1;
}
