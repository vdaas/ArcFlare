"""ArcFlare: high-performance ANN index with unified Config / AdvancedConfig API."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Optional, Union

import numpy as np
import arcflare_ext
from arcflare_ext import SetIndex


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
}

_REORDER_MAP = {
    "auto": ReorderMode.AUTO,
    "none": ReorderMode.NONE,
    "bfs": ReorderMode.BFS,
    "rcm": ReorderMode.RCM,
    "gorder": ReorderMode.GORDER,
}


def _parse_reorder(r: Union[ReorderMode, str]) -> ReorderMode:
    if isinstance(r, ReorderMode):
        return r
    key = str(r).lower()
    if key not in _REORDER_MAP:
        raise ValueError(
            f"Unsupported reorder_mode {r!r}; expected auto, none, bfs, rcm, or gorder"
        )
    return _REORDER_MAP[key]


def _parse_metric(m: Union[Metric, str]) -> Metric:
    if isinstance(m, Metric):
        return m
    key = str(m).lower()
    if key not in _METRIC_MAP:
        raise ValueError(f"Unsupported metric {m!r}; expected l2, cosine, ip, or hamming")
    return _METRIC_MAP[key]


def _parse_quant(q: Union[Quantization, str]) -> Quantization:
    if isinstance(q, Quantization):
        return q
    key = str(q).lower()
    if key not in _QUANT_MAP:
        raise ValueError(
            f"Unsupported quantization {q!r}; expected auto, sq4u, perdim_sq8, fp16, rabitq1, or rabitq4"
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
    reorder_mode: Union[ReorderMode, str] = ReorderMode.AUTO
    seed: int = 42
    n_threads: int = 0
    batch_size: int = 50000
    k_clusters: int = 32
    n_entry_points: int = 8
    n_cluster_seeds: int = 32
    ood_k_use: int = 0
    ood_max_extra_deg: int = 0
    ood_max_total_deg: int = 0


@dataclass
class Config:
    dimension: int = 128
    metric: Union[Metric, str] = Metric.L2
    m: int = 24
    ef_construction: int = 200
    quantization: Union[Quantization, str] = Quantization.AUTO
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
        dimension: Union[int, Config] = 128,
        metric: Union[Metric, str] = Metric.L2,
        m: int = 24,
        ef_construction: int = 200,
        quantization: Union[Quantization, str] = Quantization.AUTO,
        advanced: Optional[AdvancedConfig] = None,
        *,
        config: Optional[Config] = None,
        _impl: Optional[arcflare_ext.UnifiedIndex] = None,
    ) -> None:
        if _impl is not None:
            self._impl = _impl
            self._metric = Metric(_impl.metric())
            self.config = Config(dimension=_impl.dimension(), metric=self._metric)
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
        k: Union[int, SearchConfig] = 10,
        ef: int = 0,
        n_threads: int = 0,
        advanced: Optional[AdvancedSearchConfig] = None,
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
        k: Optional[int] = None,
        ef: Optional[int] = None,
        config: Optional[SearchConfig] = None,
        out: Optional[np.ndarray] = None,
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
        k: Optional[int] = None,
        ef: Optional[int] = None,
        n_threads: int = 0,
        config: Optional[SearchConfig] = None,
        out: Optional[np.ndarray] = None,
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

    def remove(self, node_id: int) -> bool:
        return bool(self._impl.remove(int(node_id)))

    def save(self, directory: str) -> None:
        self._impl.save(directory)

    @classmethod
    def load(cls, directory: str) -> "Index":
        return cls(_impl=arcflare_ext.UnifiedIndex.load(directory))

    def __len__(self) -> int:
        return len(self._impl)


__all__ = [
    "Metric",
    "Quantization",
    "ReorderMode",
    "AdvancedConfig",
    "Config",
    "AdvancedSearchConfig",
    "SearchConfig",
    "Index",
    "SetIndex",
]
