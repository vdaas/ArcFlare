# CLI and Tools Reference

```text
arcflare <subcommand> [args...]
```

Run a subcommand without arguments (or with `--help`) to print its usage. `idx_dir` holds either a Unified index (`arcflare_unified.meta` / `binary.afidx`) or a legacy graph (`aqindex` and `mt_*.bin`).

## Global Flags

| Flag              | Description                                                     |
| ----------------- | --------------------------------------------------------------- |
| `-h`, `--help`    | Show help (also `arcflare help <subcommand>`)                   |
| `-V`, `--version` | Print CLI version                                               |
| `-q`, `--quiet`   | Suppress progress logs on stderr                                |
| `--json`          | Emit structured JSON output (implies `--quiet` where supported) |
| `--format=<fmt>`  | Output format (`table`, `csv`, `json`) where supported          |

## Supported Vector Input Formats (No HDF5 Required)

`create`, `query`, `search`, `insert`, `update`, and `batch-insert` accept `.fvecs`, `.bvecs`, `.csv`, `.tsv`, `.jsonl`/`.ndjson` (including `{"vector": [...], "attrs": {...}}`), stdin `-`, and inline `--vec v1,v2,...`. `.h5`/`.hdf5` is enabled when built with `libhdf5-dev` (`-DARCFLARE_CLI_ENABLE_HDF5=ON`, default).

## Quick Workflow (Unified Index)

| Subcommand    | Usage                                                                                                                                                                                                      | Description                                                                                                                                    |
| ------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `create`      | `<idx_dir> -i\|--input <file\|-> [--input-format=auto\|fvecs\|bvecs\|csv\|tsv\|jsonl\|ndjson\|hdf5] [--metric=l2\|cosine\|ip\|hamming] [--m=24] [--efc=200] [--quant=auto] [--reorder=auto] [--threads=0]` | One-step Unified index creation; JSONL `attrs` are indexed automatically.                                                                      |
| `query`       | `<idx_dir> (--vec <v,...> \| --input <file\|-> [--row=0]) [-k 10] [--ef=64] [--filter "<expr>"] [--format=table\|csv\|json]`                                                                               | Query a Unified or legacy index. Filter syntax: `==`, `!=`, `<`, `<=`, `>`, `>=`, `BETWEEN`, `IN`, `AND`, `OR`, `NOT`, `(...)`.                |
| `attr`        | `<idx_dir> set <id> <field> <value> [--type=auto\|int\|float\|str]` / `remove <id>`                                                                                                                        | Manage metadata attributes on a Unified index.                                                                                                 |
| `verify`      | `<idx_dir> [--json]`                                                                                                                                                                                       | Load and verify on-disk checksums (Unified or legacy); exits non-zero on corruption.                                                           |
| `export`      | `<idx_dir> [--output <file\|->] [--format=csv\|jsonl\|fvecs]`                                                                                                                                              | Export live stored dense vectors.                                                                                                              |
| `rebalance`   | `<idx_dir> [--m=0] [--efc=0] [--json]`                                                                                                                                                                     | Rebuild the HNSW graph and re-calibrate quantization over live vectors.                                                                        |
| `shell`       | `<idx_dir>`                                                                                                                                                                                                | Interactive REPL keeping an index resident in RAM (`info`, `query`, `insert`, `remove`, `attr`, `flush`, `rebalance`, `save`, `help`, `quit`). |
| `completions` | `<bash\|zsh\|fish>`                                                                                                                                                                                        | Print shell completion script to stdout.                                                                                                       |

## Subcommands (Core & Legacy Compatible)

| Subcommand     | Usage                                                                                                                                  | Description                                                                                                                                                                                  |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `batch-insert` | `<idx_dir> <file\|-> [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]`                                                      | Insert every vector (`.h5`/`.hdf5` `train` or non-HDF5 file/stdin); creates `<idx_dir>/aqindex`. `metric`: `l2`, `angular`, `cosine`, `ip`, `inner_product`, or `dot`.                       |
| `insert`       | `<idx_dir> (<file\|-> <row> \| --vec <v,...>)`                                                                                         | Insert one vector and save (auto-detects Unified or legacy index).                                                                                                                           |
| `build`        | `<idx_dir> [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]`                                                                | Load `aqindex`, build multi-tier structures, reorder (`gorder`, `bfs`, `none`), and save. **Remaps internal IDs**; IDs from prior `get-object`/`remove`/`update` calls are invalidated.      |
| `search`       | `<idx_dir> (<file\|-> [row=0] [k=10] [ef=60] [beam_mode=auto] \| --vec <v,...>)`                                                       | Search k-NN (auto-detects Unified or legacy dense index); prints `id,distance` per line (`beam_mode`: `auto`, `fp16`, or `sq4u`; `RaBitQ` is configured via C++/SDK `Config::quantization`). |
| `bench`        | See below                                                                                                                              | Measure recall and QPS against HDF5 ground truth.                                                                                                                                            |
| `hnsw-build`   | `<idx_dir> [M=32] [ef_construction=200] [reorder=none] [n_threads=0] [seed=42] [--alpha=1.0] [--keep-pruned=0] [--m0=0] [--upper-m=0]` | Build a native HNSW graph (level-0 + `mt_hnsw_upper.bin`) from stored vectors, optionally reorder, and save in place.                                                                        |
| `upper-build`  | `<idx_dir> [out_dir=<idx_dir>] [--m=32] [--efc=200] [--seed=42]`                                                                       | Build native HNSW upper layers on an existing graph and write `<out_dir>/mt_hnsw_upper.bin`.                                                                                                 |
| `sq4u-build`   | `<idx_dir> [out_dir=<idx_dir>] [--pca-dim=N]`                                                                                          | Build the `SQ4U` store and write `<out_dir>/mt_sq4u.bin`.                                                                                                                                    |
| `update`       | `<idx_dir> <id> (<file\|-> <row> \| --vec <v,...>)`                                                                                    | Replace a stored vector by ID (auto-detects Unified or legacy index).                                                                                                                        |
| `remove`       | `<idx_dir> <id>`                                                                                                                       | Mark a vector as a tombstone.                                                                                                                                                                |
| `get-object`   | `<idx_dir> <id>`                                                                                                                       | Print a stored vector.                                                                                                                                                                       |
| `save`         | `<src_idx_dir> <dst_dir>`                                                                                                              | Copy index files to another directory.                                                                                                                                                       |
| `load`         | `<idx_dir>`                                                                                                                            | Load and summarize an index.                                                                                                                                                                 |
| `info`         | `<idx_dir>`                                                                                                                            | Show metadata and file sizes.                                                                                                                                                                |
| `config`       | `<idx_dir>`                                                                                                                            | Show index parameters.                                                                                                                                                                       |

## `arcflare bench`

```text
arcflare bench <idx_dir> <hdf5_path>
  [k=10] [ef=60] [n_threads=4] [beam_mode=auto] [term_eps=-1.0]
  [--hnsw-seed=1] [--pf2hop=1] [--sq4u=1] [--perdim-sq8=1]
  [--rerank-factor=N] [--rerank-n=N]
  [--save-dir=DIR] [--contend=N] [--batch=0|1]
```

Positional arguments follow the order shown; `--key=value` flags may appear anywhere. Prints `recall@k`, `agg_QPS`, `P50(us)`, `P99(us)`, and `recall_id` / `recall_annb`, and exits with status `1` when `recall_id < 0.99`.

- `--hnsw-seed`, `--pf2hop`, `--sq4u`, `--perdim-sq8`, `--rerank-*` map directly to `SearchParameters` (boolean flags default to `0`/disabled in `arcflare bench`; `--batch` defaults to `-1` = auto when `n_threads > 1 && contend == 0`). `beam_mode` in CLI accepts `auto`, `fp16`, or `sq4u`.
- `--save-dir=DIR` saves the loaded index to `DIR`.
- `--contend=N` pins the measured thread to one core and runs `N` pinned background threads on the same queries (forces `n_threads=1`).

## Standalone Tools (`build/tests/`)

| Tool              | Usage                                                                                                                                                                                     |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_index`     | `<hdf5_path> <out_dir> [max_edges=64] [k_clusters=256] [alpha=1.2] [metric=l2] [reorder=gorder] [rebuild_k=0] [n_threads=0] [batch_size=50000] [n_entry_points=32] [n_cluster_seeds=128]` |
| `bench_set_index` | Recall and QPS benchmark for `SetIndex` on a sparse Jaccard HDF5 file (e.g., `kosarak-jaccard`).                                                                                          |
