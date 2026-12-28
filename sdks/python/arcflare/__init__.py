"""ArcFlare: high-performance ANN index with unified Config / AdvancedConfig API."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
import os
from typing import Any

import numpy as np
import arcflare_ext
from arcflare_ext import Filter, SetIndex


class Metric(IntEnum):
    L2 = 0
    COSINE = 1
    INNER_PRODUCT = 2
    HAMMING = 3


class Quantization(IntEnum):
    """Navigation quantizer mode (AUTO picks SQ4U; PerDimSQ8 for IP dim<=256; RABITQ1/4 opt-in)."""

    AUTO = 0  # SQ4U for dense (PerDimSQ8 for InnerProduct dim<=256), binary for Hamming
    SQ4U = 1  # 4-bit symmetric scalar quantization + fast-scan (peak QPS default)
    PERDIM_SQ8 = 2  # Per-dimension 8-bit quantization (strong on OOD / high-dim IP)
    FP16 = 3  # Uncompressed FP16 beam
    RABITQ1 = 4  # Opt-in 1-bit inline RaBitQ (~4x lower quantizer RAM)
    RABITQ4 = 5  # Opt-in ExRaBitQ (1+3 bit) full-dim quantization (high-D / max recall)
    UINT7 = 6  # Opt-in 7-bit unsigned affine quantization (L2 / Cosine)
    RABITQFS = 7  # Opt-in transposed FastScan co-located RaBitQ (auto 4b/2b/1b)


class Sq4uLayout(IntEnum):
    UNIFORM4B = 0
    COMPACT2B = 1
    MIXED42B = 2
    AUTO = 3


class ReorderMode(IntEnum):
    AUTO = 0
    NONE = 1
    BFS = 2
    RCM = 3
    GORDER = 4


_METRIC_MAP = {
    "l2": Metric.L2,
    "euclidean": Metric.L2,
    "cosine": Metric.COSINE,
    "angular": Metric.COSINE,
    "normalized": Metric.COSINE,
    "ip": Metric.INNER_PRODUCT,
    "dot": Metric.INNER_PRODUCT,
    "inner_product": Metric.INNER_PRODUCT,
    "hamming": Metric.HAMMING,
}

_QUANT_MAP = {
    "auto": Quantization.AUTO,
    "sq4u": Quantization.SQ4U,
    "perdim_sq8": Quantization.PERDIM_SQ8,
    "fp16": Quantization.FP16,
    "rabitq1": Quantization.RABITQ1,
    "rabitq4": Quantization.RABITQ4,
    "uint7": Quantization.UINT7,
    "rabitqfs": Quantization.RABITQFS,
}

_SQ4U_LAYOUT_MAP = {
    "uniform4b": Sq4uLayout.UNIFORM4B,
    "compact2b": Sq4uLayout.COMPACT2B,
    "mixed42b": Sq4uLayout.MIXED42B,
    "auto": Sq4uLayout.AUTO,
}


def _parse_sq4u_layout(v: Sq4uLayout | str) -> Sq4uLayout:
    if isinstance(v, Sq4uLayout):
        return v
    key = str(v).lower()
    if key not in _SQ4U_LAYOUT_MAP:
        raise ValueError(
            f"Unsupported sq4u_layout {v!r}; expected uniform4b, compact2b, mixed42b, or auto"
        )
    return _SQ4U_LAYOUT_MAP[key]

_REORDER_MAP = {
    "auto": ReorderMode.AUTO,
    "none": ReorderMode.NONE,
    "bfs": ReorderMode.BFS,
    "rcm": ReorderMode.RCM,
    "gorder": ReorderMode.GORDER,
}


def _parse_reorder(r: ReorderMode | str) -> ReorderMode:
    if isinstance(r, ReorderMode):
        return r
    key = str(r).lower()
    if key not in _REORDER_MAP:
        raise ValueError(
            f"Unsupported reorder_mode {r!r}; expected auto, none, bfs, rcm, or gorder"
        )
    return _REORDER_MAP[key]


def _parse_metric(m: Metric | str) -> Metric:
    if isinstance(m, Metric):
        return m
    key = str(m).lower()
    if key not in _METRIC_MAP:
        raise ValueError(f"Unsupported metric {m!r}; expected l2, cosine, ip, or hamming")
    return _METRIC_MAP[key]


def _parse_quant(q: Quantization | str) -> Quantization:
    if isinstance(q, Quantization):
        return q
    key = str(q).lower()
    if key not in _QUANT_MAP:
        raise ValueError(
            f"Unsupported quantization {q!r}; expected auto, sq4u, perdim_sq8, fp16, rabitq1, rabitq4, uint7, or rabitqfs"
        )
    return _QUANT_MAP[key]


@dataclass
class AdvancedConfig:
    alpha: float = 1.0
    m0: int = 0
    upper_m: int = 16
    keep_pruned: bool = False
    pca_dim: int = -1
    reorder: bool = True
    reorder_mode: ReorderMode | str = ReorderMode.AUTO
    seed: int = 42
    n_threads: int = 0
    batch_size: int = 50000
    k_clusters: int = 32
    n_entry_points: int = 8
    n_cluster_seeds: int = 32
    ood_k_use: int = 0
    ood_max_extra_deg: int = 0
    ood_max_total_deg: int = 0
    skip_global_graph: bool = False
    defer_build: bool = False
    build_scan_tier: bool = False
    routing_pq_m: int = 0
    avq_threshold: float = -1.0
    coloc_ram_cap_bytes: int = 0
    emeans_clusters: int = 0
    sq4u_layout: Sq4uLayout | str = Sq4uLayout.UNIFORM4B
    rabitq_fs_bits: int = 0
    rabitq_fs_dim: int = 0
    quantized_build: bool = False
    shuffle_order: bool = False
    refine_passes: int = 0
    refine_alpha: float = 1.15
    refine_efc: int = 0


@dataclass
class Config:
    dimension: int = 128
    metric: Metric | str = Metric.L2
    m: int = 24
    ef_construction: int = 200
    quantization: Quantization | str = Quantization.AUTO
    advanced: AdvancedConfig = field(default_factory=AdvancedConfig)


@dataclass
class AdvancedSearchConfig:
    rerank_n: int = 0
    term_eps: float = -1.0
    hnsw_seed: bool = True
    pf2hop: bool = True
    n_probe: int = 1
    max_visits: int = 0
    rerank_factor: int = 0
    n_cluster_probe: int = 0
    n_cluster_seeds: int = 0
    cap_cluster_members: int = 0
    adaptive_probe_ratio: float = 0.0
    presort_seed_mult: int = 0
    scan_reorder: int = -1
    adaptive_stop: float = 0.0


@dataclass
class SearchConfig:
    k: int = 10
    ef: int = 0
    n_threads: int = 0
    advanced: AdvancedSearchConfig = field(default_factory=AdvancedSearchConfig)


class Index:
    """Unified ArcFlare index supporting L2, Cosine, InnerProduct, and Hamming."""

    def __init__(
        self,
        dimension: int | Config = 128,
        metric: Metric | str = Metric.L2,
        m: int = 24,
        ef_construction: int = 200,
        quantization: Quantization | str = Quantization.AUTO,
        advanced: AdvancedConfig | None = None,
        *,
        config: Config | None = None,
        _impl: arcflare_ext.UnifiedIndex | None = None,
    ) -> None:
        if _impl is not None:
            self._impl = _impl
            self._metric = Metric(_impl.metric())
            self.config = Config(
                dimension=_impl.dimension(),
                metric=self._metric,
                m=_impl.m(),
                ef_construction=_impl.ef_construction(),
                quantization=Quantization(_impl.quantization()),
            )
            self._bind_hot_paths()
            return

        if config is not None:
            cfg = config
        elif isinstance(dimension, Config):
            cfg = dimension
        else:
            cfg = Config(
                dimension=int(dimension),
                metric=metric,
                m=int(m),
                ef_construction=int(ef_construction),
                quantization=quantization,
                advanced=advanced if advanced is not None else AdvancedConfig(),
            )

        self._metric = _parse_metric(cfg.metric)
        q_enum = _parse_quant(cfg.quantization)
        adv = cfg.advanced
        self.config = Config(
            dimension=int(cfg.dimension),
            metric=self._metric,
            m=int(cfg.m),
            ef_construction=int(cfg.ef_construction),
            quantization=q_enum,
            advanced=adv,
        )
        self._impl = arcflare_ext.UnifiedIndex(
            dimension=self.config.dimension,
            metric=int(self._metric),
            m=self.config.m,
            ef_construction=self.config.ef_construction,
            quantization=int(q_enum),
            alpha=float(adv.alpha),
            m0=int(adv.m0),
            upper_m=int(adv.upper_m),
            keep_pruned=bool(adv.keep_pruned),
            pca_dim=int(adv.pca_dim),
            reorder=bool(adv.reorder),
            reorder_mode=int(_parse_reorder(adv.reorder_mode)),
            seed=int(adv.seed),
            n_threads=int(adv.n_threads),
            batch_size=int(adv.batch_size),
            k_clusters=int(adv.k_clusters),
            n_entry_points=int(adv.n_entry_points),
            n_cluster_seeds=int(adv.n_cluster_seeds),
            ood_k_use=int(adv.ood_k_use),
            ood_max_extra_deg=int(adv.ood_max_extra_deg),
            ood_max_total_deg=int(adv.ood_max_total_deg),
            skip_global_graph=bool(adv.skip_global_graph),
            defer_build=bool(adv.defer_build),
            build_scan_tier=bool(adv.build_scan_tier),
            routing_pq_m=int(adv.routing_pq_m),
            avq_threshold=float(adv.avq_threshold),
            coloc_ram_cap_bytes=int(adv.coloc_ram_cap_bytes),
            emeans_clusters=int(adv.emeans_clusters),
            sq4u_layout=int(_parse_sq4u_layout(adv.sq4u_layout)),
            rabitq_fs_bits=int(adv.rabitq_fs_bits),
            rabitq_fs_dim=int(adv.rabitq_fs_dim),
            quantized_build=bool(adv.quantized_build),
            shuffle_order=bool(adv.shuffle_order),
            refine_passes=int(adv.refine_passes),
            refine_alpha=float(adv.refine_alpha),
            refine_efc=int(adv.refine_efc),
        )
        self._bind_hot_paths()

    def _bind_hot_paths(self) -> None:
        self.prepare_query = self._impl.prepare_query
        self.run_prepared_query = self._impl.run_prepared_query
        self.prepare_batch_query = self._impl.prepare_batch_query
        self.run_batch_query = self._impl.run_batch_query
        self.clear_prepared = self._impl.clear_prepared
        self.search_into = self._impl.search_into
        self.search_batch_into = self._impl.search_batch_into
        self._search_config = SearchConfig(k=10, ef=64)
        self._apply_search_config(self._search_config)

    def _apply_search_config(self, sc: SearchConfig) -> None:
        adv = sc.advanced
        self._impl.set_search_config(
            k=int(sc.k),
            ef=int(sc.ef),
            n_threads=int(sc.n_threads),
            rerank_n=int(adv.rerank_n),
            term_eps=float(adv.term_eps),
            hnsw_seed=bool(adv.hnsw_seed),
            pf2hop=bool(adv.pf2hop),
            n_probe=int(adv.n_probe),
            max_visits=int(adv.max_visits),
            rerank_factor=int(adv.rerank_factor),
            n_cluster_probe=int(adv.n_cluster_probe),
            n_cluster_seeds=int(adv.n_cluster_seeds),
            cap_cluster_members=int(adv.cap_cluster_members),
            adaptive_probe_ratio=float(adv.adaptive_probe_ratio),
            presort_seed_mult=int(adv.presort_seed_mult),
            scan_reorder=int(adv.scan_reorder),
            adaptive_stop=float(adv.adaptive_stop),
        )

    def build(self, X: np.ndarray) -> "Index":
        if self._metric == Metric.HAMMING:
            arr = np.ascontiguousarray(X, dtype=np.uint8)
            self._impl.build_binary(arr)
        elif np.asarray(X).dtype == np.uint8:
            arr = np.ascontiguousarray(X, dtype=np.uint8)
            self._impl.build_u8(arr)
        else:
            arr = np.ascontiguousarray(X, dtype=np.float32)
            self._impl.build(arr)
        return self

    def begin_build(self, expected_n: int) -> "Index":
        self._impl.begin_build(int(expected_n))
        return self

    def append_build_chunk(self, chunk: np.ndarray) -> "Index":
        arr = np.ascontiguousarray(chunk, dtype=np.float32)
        self._impl.append_build_chunk(arr)
        return self

    def finalize_build(self) -> "Index":
        self._impl.finalize_build()
        return self

    def build_ood(self, X: np.ndarray, X_learn: np.ndarray, learn_neighbors: np.ndarray) -> "Index":
        l_f32 = np.ascontiguousarray(X_learn, dtype=np.float32)
        nbrs = np.ascontiguousarray(learn_neighbors, dtype=np.int32)
        if np.asarray(X).dtype == np.uint8:
            x_u8 = np.ascontiguousarray(X, dtype=np.uint8)
            self._impl.build_ood_u8(x_u8, l_f32, nbrs)
        else:
            x_f32 = np.ascontiguousarray(X, dtype=np.float32)
            self._impl.build_ood(x_f32, l_f32, nbrs)
        return self

    def set_search_config(
        self,
        k: int | SearchConfig = 10,
        ef: int = 0,
        n_threads: int = 0,
        advanced: AdvancedSearchConfig | None = None,
    ) -> None:
        if isinstance(k, SearchConfig):
            sc = k
        else:
            sc = SearchConfig(
                k=int(k),
                ef=int(ef),
                n_threads=int(n_threads),
                advanced=advanced if advanced is not None else AdvancedSearchConfig(),
            )
        self._search_config = sc
        self._apply_search_config(sc)

    def search(
        self,
        query: np.ndarray,
        k: int | None = None,
        ef: int | None = None,
        config: SearchConfig | None = None,
        out: np.ndarray | None = None,
        bitset: np.ndarray | None = None,
        ids: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        invert: bool = False,
        n_bits: int = 0,
        filter: Filter | None = None,
    ) -> np.ndarray:
        has_override = (config is not None) or (k is not None) or (ef is not None)
        if has_override:
            base = config if config is not None else self._search_config
            call_sc = SearchConfig(
                k=int(base.k if k is None else k),
                ef=int(base.ef if ef is None else ef),
                n_threads=int(base.n_threads),
                advanced=base.advanced,
            )
            self._apply_search_config(call_sc)
        try:
            if filter is not None:
                if self._metric == Metric.HAMMING:
                    arr = np.ascontiguousarray(query, dtype=np.uint8)
                    return self._impl.search_binary_filtered_expr(arr, filter)
                arr = np.ascontiguousarray(query, dtype=np.float32)
                return self._impl.search_filtered_expr(arr, filter)
            has_filter = (bitset is not None) or (mask is not None) or (ids is not None)
            if has_filter:
                if self._metric == Metric.HAMMING:
                    arr = np.ascontiguousarray(query, dtype=np.uint8)
                    if bitset is not None:
                        b = np.ascontiguousarray(bitset, dtype=np.uint64)
                        return self._impl.search_binary_filtered_bitset(
                            arr, b, int(n_bits), bool(invert)
                        )
                    if mask is not None:
                        m = np.ascontiguousarray(mask, dtype=np.bool_)
                        return self._impl.search_binary_filtered_bool_mask(arr, m, bool(invert))
                    id_arr = np.ascontiguousarray(ids, dtype=np.uint32)
                    return self._impl.search_binary_filtered_ids(arr, id_arr)
                arr = np.ascontiguousarray(query, dtype=np.float32)
                if bitset is not None:
                    b = np.ascontiguousarray(bitset, dtype=np.uint64)
                    return self._impl.search_filtered_bitset(arr, b, int(n_bits), bool(invert))
                if mask is not None:
                    m = np.ascontiguousarray(mask, dtype=np.bool_)
                    return self._impl.search_filtered_bool_mask(arr, m, bool(invert))
                id_arr = np.ascontiguousarray(ids, dtype=np.uint32)
                return self._impl.search_filtered_ids(arr, id_arr)
            if self._metric == Metric.HAMMING:
                arr = np.ascontiguousarray(query, dtype=np.uint8)
                if out is not None:
                    self._impl.search_into(arr, out)
                    return out
                return self._impl.search_binary(arr)
            arr = np.ascontiguousarray(query, dtype=np.float32)
            if out is not None:
                self._impl.search_into(arr, out)
                return out
            return self._impl.search_f32(arr)
        finally:
            if has_override:
                self._apply_search_config(self._search_config)

    def search_batch(
        self,
        queries: np.ndarray,
        k: int | None = None,
        ef: int | None = None,
        n_threads: int = 0,
        config: SearchConfig | None = None,
        out: np.ndarray | None = None,
        bitset: np.ndarray | None = None,
        invert: bool = False,
        n_bits: int = 0,
        filter: Filter | None = None,
    ) -> np.ndarray:
        has_override = (
            (config is not None) or (k is not None) or (ef is not None) or (n_threads != 0)
        )
        if has_override:
            base = config if config is not None else self._search_config
            call_sc = SearchConfig(
                k=int(base.k if k is None else k),
                ef=int(base.ef if ef is None else ef),
                n_threads=int(n_threads if n_threads != 0 else base.n_threads),
                advanced=base.advanced,
            )
            self._apply_search_config(call_sc)
        try:
            if filter is not None:
                if self._metric == Metric.HAMMING:
                    arr = np.ascontiguousarray(queries, dtype=np.uint8)
                    return self._impl.search_binary_batch_filtered_expr(arr, filter)
                arr = np.ascontiguousarray(queries, dtype=np.float32)
                return self._impl.search_batch_filtered_expr(arr, filter)
            if bitset is not None:
                if self._metric == Metric.HAMMING:
                    arr = np.ascontiguousarray(queries, dtype=np.uint8)
                    b = np.ascontiguousarray(bitset, dtype=np.uint64)
                    return self._impl.search_binary_batch_filtered_bitset(
                        arr, b, int(n_bits), bool(invert)
                    )
                arr = np.ascontiguousarray(queries, dtype=np.float32)
                b = np.ascontiguousarray(bitset, dtype=np.uint64)
                return self._impl.search_batch_filtered_bitset(arr, b, int(n_bits), bool(invert))
            if self._metric == Metric.HAMMING:
                arr = np.ascontiguousarray(queries, dtype=np.uint8)
                if out is not None:
                    self._impl.search_batch_into(arr, out, n_threads=n_threads)
                    return out
                return self._impl.search_batch_binary(arr)
            arr = np.ascontiguousarray(queries, dtype=np.float32)
            if out is not None:
                self._impl.search_batch_into(arr, out, n_threads=n_threads)
                return out
            return self._impl.search_batch_f32(arr)
        finally:
            if has_override:
                self._apply_search_config(self._search_config)

    def insert(self, vec: np.ndarray) -> int:
        if self._metric == Metric.HAMMING:
            return int(self._impl.insert_binary(np.ascontiguousarray(vec, dtype=np.uint8)))
        return int(self._impl.insert(np.ascontiguousarray(vec, dtype=np.float32)))

    def insert_batch(self, X: np.ndarray, n_threads: int = 0) -> None:
        arr = np.ascontiguousarray(X, dtype=np.float32)
        self._impl.insert_batch(arr, int(n_threads))

    def set_attr_int(self, node_id: int, field: str, val: int) -> None:
        self._impl.set_attr_int(int(node_id), field, int(val))

    def set_attr_double(self, node_id: int, field: str, val: float) -> None:
        self._impl.set_attr_double(int(node_id), field, float(val))

    def set_attr_str(self, node_id: int, field: str, val: str) -> None:
        self._impl.set_attr_str(int(node_id), field, str(val))

    def set_attr(self, node_id: int, field: str, val: int | float | str) -> None:
        if isinstance(val, str):
            self._impl.set_attr_str(int(node_id), field, val)
        elif isinstance(val, bool):
            raise TypeError("Attribute value must be int, float, or str (not bool)")
        elif isinstance(val, int):
            self._impl.set_attr_int(int(node_id), field, val)
        elif isinstance(val, float):
            self._impl.set_attr_double(int(node_id), field, val)
        else:
            raise TypeError(f"Unsupported attribute type: {type(val).__name__}")

    def set_attrs(self, node_id: int, attrs: dict[str, int | float | str]) -> None:
        for field, val in attrs.items():
            self.set_attr(node_id, field, val)

    def remove_attrs(self, node_id: int) -> None:
        self._impl.remove_attrs(int(node_id))

    def build_tags(
        self, doc_indptr: np.ndarray, doc_tags: np.ndarray, n_tags: int | None = None
    ) -> Index:
        indptr = np.ascontiguousarray(doc_indptr, dtype=np.uint64)
        tags = np.ascontiguousarray(doc_tags, dtype=np.uint32)
        if n_tags is None:
            n_tags = int(tags.max()) + 1 if tags.size > 0 else 0
        self._impl.build_tags(indptr, tags, int(n_tags))
        return self

    def search_batch_tags(
        self,
        queries: np.ndarray,
        q_indptr: np.ndarray,
        q_tags: np.ndarray,
        k: int | None = None,
        ef: int | None = None,
        n_threads: int = 0,
    ) -> np.ndarray:
        has_override = (k is not None) or (ef is not None) or (n_threads != 0)
        if has_override:
            base = self._search_config
            call_sc = SearchConfig(
                k=int(base.k if k is None else k),
                ef=int(base.ef if ef is None else ef),
                n_threads=int(n_threads if n_threads != 0 else base.n_threads),
                advanced=base.advanced,
            )
            self._apply_search_config(call_sc)
        try:
            q_arr = np.ascontiguousarray(queries, dtype=np.float32)
            indptr = np.ascontiguousarray(q_indptr, dtype=np.uint64)
            tags = np.ascontiguousarray(q_tags, dtype=np.uint32)
            return self._impl.search_batch_tags(q_arr, indptr, tags)
        finally:
            if has_override:
                self._apply_search_config(self._search_config)

    def search_filtered(
        self,
        query: np.ndarray,
        bitset: np.ndarray | None = None,
        ids: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        invert: bool = False,
        k: int | None = None,
        ef: int | None = None,
        n_bits: int = 0,
        filter: Filter | None = None,
    ) -> np.ndarray:
        if filter is None and bitset is None and mask is None and ids is None:
            raise ValueError("search_filtered requires one of filter, bitset, mask, or ids")
        return self.search(
            query,
            k=k,
            ef=ef,
            bitset=bitset,
            ids=ids,
            mask=mask,
            invert=invert,
            n_bits=n_bits,
            filter=filter,
        )

    def search_batch_filtered(
        self,
        queries: np.ndarray,
        bitset: np.ndarray | None = None,
        invert: bool = False,
        k: int | None = None,
        ef: int | None = None,
        n_threads: int = 0,
        n_bits: int = 0,
        filter: Filter | None = None,
    ) -> np.ndarray:
        if filter is None and bitset is None:
            raise ValueError("search_batch_filtered requires filter or bitset")
        return self.search_batch(
            queries,
            k=k,
            ef=ef,
            n_threads=n_threads,
            bitset=bitset,
            invert=invert,
            n_bits=n_bits,
            filter=filter,
        )

    def remove(self, node_id: int) -> bool:
        return bool(self._impl.remove(int(node_id)))

    def rebalance(self, m: int = 0, ef_construction: int = 0) -> Index:
        self._impl.rebalance(int(m), int(ef_construction))
        return self

    def save(self, directory: os.PathLike[str] | str) -> None:
        self._impl.save(os.fspath(directory))

    @classmethod
    def load(cls, directory: os.PathLike[str] | str) -> Index:
        return cls(_impl=arcflare_ext.UnifiedIndex.load(os.fspath(directory)))

    def __len__(self) -> int:
        return len(self._impl)

    def __repr__(self) -> str:
        return (
            f"Index(dimension={self.config.dimension}, "
            f"metric={self._metric.name}, size={len(self)})"
        )

    def __enter__(self) -> Index:
        return self

    def __exit__(self, *_: Any) -> None:
        self.clear_prepared()


__all__ = [
    "Metric",
    "Quantization",
    "ReorderMode",
    "AdvancedConfig",
    "Config",
    "AdvancedSearchConfig",
    "SearchConfig",
    "Filter",
    "Index",
    "SetIndex",
]
