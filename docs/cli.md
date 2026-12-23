# CLI and Tools Reference

```text
arcflare <subcommand> [args...]
```

Run a subcommand without arguments to print its usage. `idx_dir` is a directory containing `aqindex` and `mt_*.bin` files.

## Subcommands

| Subcommand     | Usage                                                                                                                                  | Description                                                                                                                                                                                    |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `batch-insert` | `<idx_dir> <hdf5> [max_edges=64] [metric=l2] [n_threads=0] [batch_size=50000]`                                                         | Insert every `train` vector; creates `<idx_dir>/aqindex`. `metric`: `l2`, `angular`, `cosine`, `ip`, `inner_product`, or `dot`.                                                                |
| `insert`       | `<idx_dir> <hdf5> <row>`                                                                                                               | Insert `train[row]` and save the graph.                                                                                                                                                        |
| `build`        | `<idx_dir> [k_clusters=256] [alpha=1.2] [reorder=gorder] [n_threads=0]`                                                                | Load `aqindex`, build multi-tier structures, reorder (`gorder`, `bfs`, `rcm`, `none`), and save. **Remaps internal IDs**; IDs from prior `get-object`/`remove`/`update` calls are invalidated. |
| `search`       | `<idx_dir> <hdf5> <row> [k=10] [n_probe=16] [ef=60] [beam_mode=auto]`                                                                  | Search `test[row]`; prints `id,distance` per line (`beam_mode`: `auto`, `fp16`, or `sq4u`; `RaBitQ` is configured via C++/SDK `Config::quantization`).                                         |
| `bench`        | See below                                                                                                                              | Measure recall and QPS against HDF5 ground truth.                                                                                                                                              |
| `hnsw-build`   | `<idx_dir> [M=32] [ef_construction=200] [reorder=none] [n_threads=0] [seed=42] [--alpha=1.0] [--keep-pruned=0] [--m0=0] [--upper-m=0]` | Build a native HNSW graph (level-0 + `mt_hnsw_upper.bin`) from stored vectors, optionally reorder, and save in place.                                                                          |
| `upper-build`  | `<idx_dir> [out_dir=<idx_dir>] [--m=32] [--efc=200] [--seed=42]`                                                                       | Build native HNSW upper layers on an existing graph and write `<out_dir>/mt_hnsw_upper.bin`.                                                                                                   |
| `sq4u-build`   | `<idx_dir> [out_dir=<idx_dir>] [--pca-dim=N]`                                                                                          | Build the `SQ4U` store and write `<out_dir>/mt_sq4u.bin`.                                                                                                                                      |
| `update`       | `<idx_dir> <id> <hdf5> <row>`                                                                                                          | Replace a stored vector by ID with `train[row]`.                                                                                                                                               |
| `remove`       | `<idx_dir> <id>`                                                                                                                       | Mark a vector as a tombstone.                                                                                                                                                                  |
| `get-object`   | `<idx_dir> <id>`                                                                                                                       | Print a stored vector.                                                                                                                                                                         |
| `save`         | `<src_idx_dir> <dst_dir>`                                                                                                              | Copy index files to another directory.                                                                                                                                                         |
| `load`         | `<idx_dir>`                                                                                                                            | Load and summarize an index.                                                                                                                                                                   |
| `info`         | `<idx_dir>`                                                                                                                            | Show metadata and file sizes.                                                                                                                                                                  |
| `config`       | `<idx_dir>`                                                                                                                            | Show index parameters.                                                                                                                                                                         |

## `arcflare bench`

```text
arcflare bench <idx_dir> <hdf5_path>
  [k=10] [n_probe=16] [ef=60] [n_cluster_seeds=128] [presort_seed_mult=0] [n_threads=4]
  [beam_mode=auto] [adaptive_probe_ratio=0.0] [scan_reorder=-1]
  [rpq_m_retrain=0] [avq_threshold=-1] [term_eps=-1.0]
  [--cap-members=N] [--hnsw-seed=1] [--pf2hop=1] [--sq4u=1] [--perdim-sq8=1]
  [--rerank-factor=N] [--rerank-n=N] [--rpq-raw=1] [--rpq-res=1] [--retrain-k=N]
  [--save-dir=DIR] [--contend=N] [--batch=0|1]
```

Positional arguments follow the order shown; `--key=value` flags may appear anywhere. Prints `recall@k`, `agg_QPS`, `P50(us)`, `P99(us)`, and `recall_id` / `recall_annb`, and exits with status `1` when `recall_id < 0.99`.

- `--hnsw-seed`, `--pf2hop`, `--sq4u`, `--perdim-sq8`, `--cap-members`, `--rerank-*` map directly to `SearchParameters` (boolean flags default to `0`/disabled in `arcflare bench`; `--batch` defaults to `-1` = auto when `n_threads > 1 && contend == 0`). `beam_mode` in CLI accepts `auto`, `fp16`, or `sq4u`.
- `--rpq-raw=1` / `--rpq-res=1` retrain `RoutingPQ` in raw space / on residuals; `rpq_m_retrain` sets subspace count and `avq_threshold > 0` enables anisotropic training. `--retrain-k=N` retrains KMeans with `N` clusters. `--save-dir=DIR` saves the retrained index.
- `--contend=N` pins the measured thread to one core and runs `N` pinned background threads on the same queries (forces `n_threads=1`).

## Standalone Tools (`build/tests/`)

| Tool               | Usage                                                                                                                                                                                     |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `build_index`      | `<hdf5_path> <out_dir> [max_edges=64] [k_clusters=256] [alpha=1.2] [metric=l2] [reorder=gorder] [rebuild_k=0] [n_threads=0] [batch_size=50000] [n_entry_points=32] [n_cluster_seeds=128]` |
| `graft_hnsw_graph` | `<idx_dir> <hnswlib_bin_or_.adj> <out_idx_dir> [reorder]`                                                                                                                                 |
| `bench_set_index`  | Recall and QPS benchmark for `SetIndex` on a sparse Jaccard HDF5 file (e.g., `kosarak-jaccard`).                                                                                          |
