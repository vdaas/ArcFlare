# Persistence and Concurrency Model

## On-Disk Index Layout

When saving a unified `ArcFlare::Index`, a lightweight metadata sidecar (`arcflare_unified.meta`, magic `AFUI` v2; v1 files remain loadable) is written alongside the underlying engine files. Unified, dense, and binary index files are written atomically via temp file + POSIX `fsync` + `rename` followed by directory `fsync` (`SparseIndex` and `SetIndex` use `AtomicFileWriter::commit()`, which performs `fsync` + `rename` without directory `fsync`):

```text
my_index/
  arcflare_unified.meta          unified Config metadata (v2 includes AdvancedConfig extension + checksum)

  # Dense engine (L2, Cosine, InnerProduct)
  aqindex                        graph, sign quantizer, fp16 vectors, entry points (+ AFIXSUM1 checksum)
  mt_meta.bin                    metric code, d_eff, meta version
  mt_srht.bin                    SRHT rotation
  mt_idmap.bin                   internal -> external id map (after locality reorder)
  mt_hnsw_upper.bin              optional: HNSW upper layers
  mt_sq4u.bin                    optional: SQ4U store
  mt_raw_f32.bin                 optional: unscaled FP32 rerank store (AF32 + StreamHash checksum)
  mt_medoid_router.bin           optional: QuantizedMedoidRouter / e-means router (AFMR + StreamHash checksum)
  mt_rabitqfs.bin                optional: RaBitQFS FastScan store (RQFS + StreamHash checksum)
  mt_tags.bin                    optional: CSR tag inverted index and subgraphs (AFTG + StreamHash checksum)
  mt_filter_meta.bin             optional: MetadataStore sidecar (AFMF + 64-bit FNV-1a checksum; written only when attributes exist)

  # Binary engine (Metric::Hamming)
  binary.afidx                   packed binary vectors, CSR graph, HNSW upper layers, id map (+ AFBNCSUM checksum)

  # Sparse engine (SparseIndex)
  sparseindex.bin                Block-Max inverted index (AFSP0002 magic + 64-bit FNV-1a checksum)
```

Loading validates sizes, ranges, raw fingerprints, checksums, and cross-file consistency. Optional sidecars (`mt_hnsw_upper.bin`, `mt_sq4u.bin`, `mt_raw_f32.bin`, `mt_medoid_router.bin`, `mt_rabitqfs.bin`, `mt_tags.bin`, `mt_filter_meta.bin`) may be absent without breaking backward compatibility.

`flush()` consolidates pending dynamic mutations (overflow edges / paged adjacency / RaBitQFS / search caches) and, when the index is bound to a directory (set by `save(dir)` or `load(dir)`), atomically persists and `fsync`s to disk. `flush(dir)` consolidates, persists to `dir`, and updates `boundDir()`.

`update(id, vec)` and `updateBinary(id, vec)` replace an existing live vector while preserving its external ID and `MetadataStore` attributes (plus `raw_f32_` when `fp32_rerank` is enabled).

### Integrity Checksum (`AFIXSUM1`, `AFBNCSUM`, & `AFSP0002`)

`aqindex` ends with an optional 16-byte trailer (`AFIXSUM1` magic + 64-bit `StreamHash` digest over all preceding bytes), and `binary.afidx` ends with an optional 16-byte trailer (`AFBNCSUM` magic + 64-bit `StreamHash` digest); `save()` always writes the trailer, while `load()` verifies it when present. `load()` rejects files with mismatched digests, truncated trailers, or unexpected trailing bytes, while loading legacy trailer-free files unchanged. `mt_raw_f32.bin`, `mt_medoid_router.bin`, `mt_rabitqfs.bin`, `mt_tags.bin`, and `arcflare_unified.meta` v2 always carry a 64-bit `StreamHash` checksum. `SparseIndex` persists `sparseindex.bin` with an `AFSP0002` 64-byte header and a 64-bit FNV-1a checksum covering the header, CSR documents, vocabulary, block-max entries, postings, and `internal_to_external` map.

---

## Concurrency Model

| Operation                                                                                                                                          | Locking & Thread Safety                                                                                                                                                                                                                              |
| -------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `search`, `searchBatch`, `searchBatchFlat`, `size`                                                                                                 | Shared reader lock; arbitrary concurrent readers.                                                                                                                                                                                                    |
| `insert`, `insertBatch` (commit), `update`, `updateBinary`, `remove`, `flush`, `rebuild*`, `reorderForLocality`, `replaceGraphEdges`, `setRawFlat` | Exclusive writer lock; blocks concurrent readers.                                                                                                                                                                                                    |
| `setAttrInt`, `setAttrDouble`, `setAttrString`, `removeAttributes`                                                                                 | C++ `MetadataStore` uses its own internal `std::shared_mutex`; C/Go/Rust/TypeScript ABI acquires the index `unique_lock`.                                                                                                                            |
| `save`                                                                                                                                             | `ArcFlareIndex::save` acquires an exclusive lock (consolidates overflow) and `saveMultiTier` acquires a shared lock; atomic temp + `fsync` + `rename`. C/Go/Rust/TypeScript `arcflare_save` acquires a `unique_lock` (protects `bound_dir_` update). |

- **`SearchContext`**: Not thread-safe across threads; allocate one `SearchContext` per worker thread (`searchBatch` manages per-thread contexts automatically).
- **Bindings**: The C SDK (`arcflare_c.cpp`, used by C, Go, Rust, and TypeScript) wraps index access in a per-index `std::shared_mutex`. The Python binding (`PyUnifiedIndex`) holds per-instance scratch buffers and releases the GIL during `search*` / `run_batch_query` for C++ OpenMP parallelism, so concurrent Python threads must not share one `Index` instance without external synchronization.
- **`SetIndex` / `SparseIndex`**: `SetIndex::search` and `SparseIndex::search` / `SparseIndex::searchBatch` are safe concurrently with other searches (per-thread scratch); `build`, `load`, and `search` must not overlap.
