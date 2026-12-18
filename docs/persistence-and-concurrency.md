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

  # Binary engine (Metric::Hamming)
  binary.afidx                   packed binary vectors, CSR graph, HNSW upper layers, id map
```

Loading validates sizes, ranges, and cross-file consistency. Optional sidecars (`mt_hnsw_upper.bin`, `mt_sq4u.bin`) may be absent without breaking backward compatibility.

### Integrity Checksum (`AFIXSUM1`)

`aqindex` ends with an optional 16-byte trailer (`AFIXSUM1` magic + 64-bit `StreamHash` digest over all preceding bytes). `load()` rejects files with mismatched digests, truncated trailers, or unexpected trailing bytes, while loading legacy trailer-free files unchanged.

---

## Concurrency Model

| Operation | Locking & Thread Safety |
| --- | --- |
| `search`, `searchBatch`, `searchBatchFlat`, `size` | Shared reader lock; arbitrary concurrent readers. |
| `insert`, `insertBatch` (commit), `remove`, `rebuild*`, `reorderForLocality`, `replaceGraphEdges`, `setRawFlat` | Exclusive writer lock; blocks concurrent readers. |
| `save` | Not internally locked; caller must serialize against concurrent writers. |

- **`SearchContext`**: Not thread-safe across threads; allocate one `SearchContext` per worker thread (`searchBatch` manages per-thread contexts automatically).
- **Bindings**: C and Python bindings wrap index access in a per-index `shared_mutex` (Python releases the GIL while waiting/searching).
- **`SetIndex`**: `SetIndex::search` is safe concurrently with other searches; `build`, `load`, and `search` must not overlap.
