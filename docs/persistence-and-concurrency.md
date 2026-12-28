# Persistence and Concurrency Model

## On-Disk Index Layout

When saving a unified `ArcFlare::Index`, a lightweight metadata sidecar (`arcflare_unified.meta`, magic `AFUI` v1) is written alongside the underlying engine files:

```text
my_index/
  arcflare_unified.meta          unified Config metadata (metric, quantization, MIPS max_norm, etc.)

  # Dense engine (L2, Cosine, InnerProduct)
  aqindex                        graph, sign quantizer, fp16 vectors, entry points
  mt_meta.bin                    metric code, d_eff, meta version, RoutingPQ subspace count
  mt_srht.bin, mt_kmeans.bin     SRHT rotation, KMeans centroids
  mt_cids.bin                    cluster id per node
  mt_routing_pq_codebook.bin     RoutingPQ codebook
  mt_routing_pq_codes.bin        per-node RoutingPQ codes and norms
  mt_routing_pq_store.bin        packed neighbor-code blocks
  mt_idmap.bin                   internal -> external id map (after locality reorder)
  bapq_perm.bin / saq_rots.bin   BAPQ permutation / SAQ subspace rotations
  mt_rpq_meta.bin / mt_rpq_res.bin   raw-space / residual RoutingPQ metadata
  mt_hnsw_upper.bin              optional: HNSW upper layers
  mt_sq4u.bin                    optional: SQ4U store
  mt_filter_meta.bin             optional: MetadataStore sidecar (written only when attributes exist)

  # Binary engine (Metric::Hamming)
  binary.afidx                   packed binary vectors, CSR graph, HNSW upper layers, id map

  # Sparse engine (SparseIndex)
  sparseindex.bin                Block-Max inverted index (AFSP0002 magic + 64-bit FNV-1a checksum)
```

Loading validates sizes, ranges, and cross-file consistency. Optional sidecars (`mt_hnsw_upper.bin`, `mt_sq4u.bin`, `mt_filter_meta.bin`) may be absent without breaking backward compatibility. `Uint7`, `RaBitQ1`, and `RaBitQ4` have no separate on-disk sidecar files: `arcflare_unified.meta` records `resolved_quant`, and `ArcFlare::Index::load()` rebuilds them in memory on load.

### Integrity Checksum (`AFIXSUM1` & `AFSP0002`)

`aqindex` ends with an optional 16-byte trailer (`AFIXSUM1` magic + 64-bit `StreamHash` digest over all preceding bytes). `load()` rejects files with mismatched digests, truncated trailers, or unexpected trailing bytes, while loading legacy trailer-free files unchanged. `SparseIndex` persists `sparseindex.bin` with an `AFSP0002` 64-byte header and a 64-bit FNV-1a checksum covering the header, CSR documents, vocabulary, block-max entries, postings, and `internal_to_external` map.

---

## Concurrency Model

| Operation                                                                                                       | Locking & Thread Safety                                                                                                             |
| --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `search`, `searchBatch`, `searchBatchFlat`, `size`                                                              | Shared reader lock; arbitrary concurrent readers.                                                                                   |
| `insert`, `insertBatch` (commit), `remove`, `rebuild*`, `reorderForLocality`, `replaceGraphEdges`, `setRawFlat` | Exclusive writer lock; blocks concurrent readers.                                                                                   |
| `setAttrInt`, `setAttrDouble`, `setAttrString`, `removeAttributes`                                              | C++ `MetadataStore` uses its own internal `std::shared_mutex`; C/Go/Rust/TypeScript ABI acquires the index `unique_lock`.                      |
| `save`                                                                                                          | Not internally locked in C++; caller must serialize against concurrent writers. C/Go/Rust/TypeScript `arcflare_save` acquires a `shared_lock`. |

- **`SearchContext`**: Not thread-safe across threads; allocate one `SearchContext` per worker thread (`searchBatch` manages per-thread contexts automatically).
- **Bindings**: The C SDK (`arcflare_c.cpp`, used by C, Go, Rust, and TypeScript) wraps index access in a per-index `std::shared_mutex`. The Python binding (`PyUnifiedIndex`) holds per-instance scratch buffers and releases the GIL during `search*` / `run_batch_query` for C++ OpenMP parallelism, so concurrent Python threads must not share one `Index` instance without external synchronization.
- **`SetIndex` / `SparseIndex`**: `SetIndex::search` and `SparseIndex::search` / `SparseIndex::searchBatch` are safe concurrently with other searches (per-thread scratch); `build`, `load`, and `search` must not overlap.
