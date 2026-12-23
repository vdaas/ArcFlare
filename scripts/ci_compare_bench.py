#!/usr/bin/env python3
"""Self-contained CI benchmark runner comparing ArcFlare against top ANN-Benchmarks engines."""

import argparse
import gc
import importlib.metadata
import json
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

import h5py
import numpy as np

from ci_merge_summary import build_summary

ANNB_BASE_URL = "https://ann-benchmarks.com"
_K = 10

DATASETS: dict[str, dict[str, Any]] = {
    "fashion-mnist-784-euclidean": {
        "hdf5": "fashion-mnist-784-euclidean.hdf5",
        "metric": "euclidean",
        "angular": False,
        "shape": "60K x 784D",
        "ngt": {
            "metric": "2",
            "ang": False,
            "dsub": 2,
            "anng_edge": 100,
            "anng_search_edge": 40,
            "anng_eps": 0.1,
        },
        "scann": {
            "dist": "squared_l2",
            "angular": False,
            "n_leaves": 300,
            "avq": 0.2,
            "dpb": 4,
            "sweeps": [(4, 40), (6, 60), (10, 100), (15, 160), (25, 250), (40, 400)],
        },
        "af": {
            "mode": "sq4u",
            "M": 48,
            "hnsw_m": 24,
            "K": 256,
            "alpha": 1.4,
            "metric": "l2",
            "reorder": "gorder",
            "graft_reorder": "bfs",
            "pca_dim": 256,
            "rerank_n": 24,
            "sweeps_quick": [
                (12, 24, -1.0),
                (13, 28, -1.0),
                (16, 24, -1.0),
                (20, 28, -1.0),
                (29, 32, -1.0),
                (32, 36, -1.0),
            ],
            "sweeps_full": [
                (10, 24, -1.0),
                (12, 24, -1.0),
                (13, 28, -1.0),
                (16, 24, -1.0),
                (20, 28, -1.0),
                (26, 32, -1.0),
                (29, 32, -1.0),
                (32, 36, -1.0),
                (40, 48, -1.0),
            ],
        },
    },
    "mnist-784-euclidean": {
        "hdf5": "mnist-784-euclidean.hdf5",
        "metric": "euclidean",
        "angular": False,
        "shape": "60K x 784D",
        "ngt": {
            "metric": "2",
            "ang": False,
            "dsub": 2,
            "anng_edge": 100,
            "anng_search_edge": 40,
            "anng_eps": 0.1,
        },
        "scann": {
            "dist": "squared_l2",
            "angular": False,
            "n_leaves": 300,
            "avq": 0.2,
            "dpb": 4,
            "sweeps": [(4, 40), (6, 60), (10, 100), (15, 160), (25, 250), (40, 400)],
        },
        "af": {
            "mode": "sq4u",
            "M": 32,
            "hnsw_m": 16,
            "K": 256,
            "alpha": 1.4,
            "metric": "l2",
            "reorder": "gorder",
            "graft_reorder": "bfs",
            "pca_dim": 128,
            "rerank_n": 24,
            "sweeps_quick": [
                (11, 20, -1.0),
                (12, 28, -1.0),
                (13, 20, -1.0),
                (13, 24, -1.0),
                (16, 28, -1.0),
                (17, 32, -1.0),
                (31, 48, -1.0),
                (34, 48, -1.0),
            ],
            "sweeps_full": [
                (10, 20, -1.0),
                (12, 28, -1.0),
                (13, 20, -1.0),
                (13, 24, -1.0),
                (16, 28, -1.0),
                (17, 32, -1.0),
                (22, 36, -1.0),
                (31, 48, -1.0),
                (34, 48, -1.0),
                (48, 56, -1.0),
            ],
        },
    },
    "lastfm-64-dot": {
        "hdf5": "lastfm-64-dot.hdf5",
        "metric": "dot (65D angular transform)",
        "angular": True,
        "shape": "292K x 65D",
        "ngt": {
            "metric": "2",
            "ang": True,
            "norm_l2": True,
            "dsub": 1,
            "anng_edge": 64,
            "anng_search_edge": 30,
            "anng_eps": 0.08,
        },
        "scann": {
            "dist": "dot_product",
            "angular": True,
            "n_leaves": 1000,
            "avq": 0.2,
            "dpb": 1,
            "sweeps_quick": [(60, 200), (200, 700), (400, 1400), (700, 2500)],
            "sweeps": [(30, 120), (60, 200), (120, 400), (200, 700), (350, 1200), (700, 2500)],
        },
        "af": {
            "mode": "fp16_hs",
            "M": 48,
            "hnsw_m": 24,
            "K": 256,
            "alpha": 1.4,
            "metric": "angular",
            "reorder": "gorder",
            "graft_reorder": "bfs",
            "perdim_sq8": 1,
            "rerank_n": 12,
            "sweeps_quick": [17, 18, 28, 29, 30, 96, 100, 104],
            "sweeps_full": [16, 17, 18, 22, 28, 29, 30, 48, 72, 96, 100, 104, 110],
        },
    },
    "nytimes-256-angular": {
        "hdf5": "nytimes-256-angular.hdf5",
        "metric": "angular",
        "angular": True,
        "shape": "290K x 256D",
        "ngt": {
            "metric": "E",
            "ang": True,
            "replace_zeros": True,
            "dsub": 2,
            "anng_edge": 20,
            "anng_search_edge": 20,
            "anng_eps": 0.05,
        },
        "scann": {
            "dist": "dot_product",
            "angular": True,
            "n_leaves": 2000,
            "avq": 0.2,
            "dpb": 2,
            "sweeps_quick": [(120, 400), (400, 1200), (1000, 3000), (1600, 5000)],
            "sweeps": [
                (120, 400),
                (220, 700),
                (400, 1200),
                (700, 2000),
                (1000, 3000),
                (1600, 5000),
            ],
        },
        "af": {
            "mode": "sq4u",
            "M": 64,
            "hnsw_m": 32,
            "K": 256,
            "alpha": 1.4,
            "metric": "angular",
            "reorder": "gorder",
            "graft_reorder": "bfs",
            "rerank_n": 48,
            "sweeps_quick": [
                (50, 32, -1.0),
                (56, 32, -1.0),
                (170, 48, -1.0),
                (320, 64, -1.0),
                (1050, 96, -1.0),
                (1250, 96, -1.0),
            ],
            "sweeps_full": [
                (50, 32, -1.0),
                (56, 32, -1.0),
                (96, 48, -1.0),
                (170, 48, -1.0),
                (320, 64, -1.0),
                (600, 80, -1.0),
                (960, 96, -1.0),
                (1050, 96, -1.0),
                (1300, 96, -1.0),
            ],
        },
    },
    "sift-128-euclidean": {
        "hdf5": "sift-128-euclidean.hdf5",
        "metric": "euclidean",
        "angular": False,
        "shape": "1M x 128D",
        "ngt": {
            "metric": "2",
            "ang": False,
            "dsub": 2,
            "anng_edge": 100,
            "anng_search_edge": 40,
            "anng_eps": 0.1,
        },
        "scann": {
            "dist": "squared_l2",
            "angular": False,
            "n_leaves": 600,
            "avq": 0.2,
            "dpb": 2,
            "sweeps": [(9, 78), (16, 120), (30, 180), (50, 360), (70, 500), (100, 800)],
        },
        "af": {
            "mode": "sq4u",
            "M": 64,
            "hnsw_m": 32,
            "K": 256,
            "alpha": 1.4,
            "metric": "l2",
            "reorder": "gorder",
            "graft_reorder": "bfs",
            "rerank_n": 20,
            "sweeps_quick": [
                (22, 20, -1.0),
                (23, 20, -1.0),
                (34, 32, -1.0),
                (35, 32, -1.0),
                (85, 48, -1.0),
                (90, 48, -1.0),
                (140, 80, -1.0),
            ],
            "sweeps_full": [
                (22, 20, -1.0),
                (23, 20, -1.0),
                (28, 24, -1.0),
                (34, 32, -1.0),
                (35, 32, -1.0),
                (48, 40, -1.0),
                (85, 48, -1.0),
                (90, 48, -1.0),
                (128, 80, -1.0),
                (160, 80, -1.0),
            ],
        },
    },
    "glove-100-angular": {
        "hdf5": "glove-100-angular.hdf5",
        "metric": "angular (d^2/2 fixed GT)",
        "angular": True,
        "fix_glove100": True,
        "shape": "1.18M x 100D",
        "ngt": {
            "metric": "E",
            "ang": True,
            "dsub": 2,
            "anng_edge": 20,
            "anng_search_edge": 20,
            "anng_eps": 0.05,
        },
        "scann": {
            "dist": "dot_product",
            "angular": True,
            "n_leaves": 2000,
            "avq": 0.2,
            "dpb": 2,
            "sweeps_quick": [(130, 150), (310, 300), (500, 500), (800, 1000)],
            "sweeps": [(60, 110), (130, 150), (170, 200), (310, 300), (500, 500), (800, 1000)],
        },
        "af": {
            "mode": "scantier_res",
            "M": 64,
            "K": 2048,
            "alpha": 1.2,
            "metric": "angular",
            "reorder": "gorder",
            "scan_qbits": 4,
            "sweeps_quick": [
                (52, 110),
                (56, 100),
                (112, 220),
                (116, 205),
                (220, 260),
                (400, 345),
                (410, 330),
                (500, 400),
            ],
            "sweeps_full": [
                (40, 80),
                (52, 110),
                (56, 100),
                (80, 150),
                (112, 220),
                (116, 205),
                (220, 260),
                (400, 345),
                (410, 330),
                (500, 400),
            ],
        },
    },
    "glove-25-angular": {
        "hdf5": "glove-25-angular.hdf5",
        "metric": "angular",
        "angular": True,
        "shape": "1.18M x 25D",
        "ngt": {
            "metric": "E",
            "ang": True,
            "dsub": 1,
            "anng_edge": 100,
            "anng_search_edge": 40,
            "anng_eps": 0.1,
        },
        "scann": {
            "dist": "dot_product",
            "angular": True,
            "n_leaves": 2000,
            "avq": 0.2,
            "dpb": 1,
            "sweeps": [(20, 60), (40, 100), (80, 160), (140, 250), (220, 400), (400, 700)],
        },
        "af": {
            "mode": "sq4u",
            "M": 64,
            "hnsw_m": 32,
            "K": 256,
            "alpha": 1.4,
            "metric": "angular",
            "reorder": "bfs",
            "graft_reorder": "bfs",
            "pf2hop": 1,
            "rerank_n": 19,
            "sweeps_quick": [
                (20, 18, -1.0),
                (21, 19, -1.0),
                (32, 26, -1.0),
                (34, 26, -1.0),
                (75, 56, -1.0),
                (80, 60, -1.0),
            ],
            "sweeps_full": [
                (20, 18, -1.0),
                (21, 19, -1.0),
                (22, 19, -1.0),
                (26, 22, -1.0),
                (32, 26, -1.0),
                (34, 26, -1.0),
                (50, 40, -1.0),
                (75, 56, -1.0),
                (80, 60, -1.0),
                (105, 76, -1.0),
            ],
        },
    },
    "gist-960-euclidean": {
        "hdf5": "gist-960-euclidean.hdf5",
        "metric": "euclidean",
        "angular": False,
        "shape": "1M x 960D",
        "ngt": {
            "metric": "2",
            "ang": False,
            "dsub": 2,
            "anng_edge": 20,
            "anng_search_edge": 20,
            "anng_eps": 0.05,
        },
        "scann": {
            "dist": "squared_l2",
            "angular": False,
            "n_leaves": 2000,
            "avq": 0.2,
            "dpb": 4,
            "sweeps": [(50, 360), (100, 800), (250, 2000), (400, 3000), (600, 5000)],
        },
        "af": {
            "mode": "sq4u",
            "M": 64,
            "hnsw_m": 32,
            "ef_construction": 200,
            "K": 256,
            "alpha": 1.5,
            "metric": "l2",
            "reorder": "gorder",
            "graft_reorder": "bfs",
            "pca_dim": 256,
            "rerank_n": 64,
            "sweeps_quick": [
                (96, 56, -1.0),
                (104, 60, -1.0),
                (108, 60, -1.0),
                (112, 60, -1.0),
                (120, 64, -1.0),
                (180, 64, -1.0),
                (196, 72, -1.0),
                (240, 80, -1.0),
                (700, 112, -1.0),
                (760, 116, -1.0),
                (790, 118, -1.0),
                (900, 128, -1.0),
            ],
            "sweeps_full": [
                (64, 48, -1.0),
                (96, 56, -1.0),
                (104, 60, -1.0),
                (108, 60, -1.0),
                (112, 60, -1.0),
                (120, 64, -1.0),
                (180, 64, -1.0),
                (196, 72, -1.0),
                (240, 80, -1.0),
                (360, 96, -1.0),
                (700, 112, -1.0),
                (760, 116, -1.0),
                (790, 118, -1.0),
                (900, 128, -1.0),
            ],
        },
    },
    "kosarak-jaccard": {
        "hdf5": "kosarak-jaccard.hdf5",
        "metric": "jaccard (set)",
        "angular": False,
        "is_set": True,
        "shape": "74.9K sets",
        "af": {
            "R": 64,
            "nnk": 64,
            "alpha": 1.05,
            "sig": 0,
            "landmark": 64,
            "sweeps_quick": [18, 20, 21, 22, 24, 35, 36, 38, 100, 104, 108, 112],
            "sweeps_full": [
                16,
                18,
                20,
                21,
                22,
                24,
                32,
                35,
                36,
                38,
                48,
                64,
                96,
                100,
                104,
                108,
                112,
                128,
            ],
        },
    },
}

NGT_SWEEPS = [
    (1.2, 0.92),
    (1.5, 0.96),
    (2.0, 0.99),
    (2.0, 1.01),
    (3.0, 1.03),
    (5.0, 1.06),
    (8.0, 1.09),
    (12.0, 1.12),
    (20.0, 1.15),
]


def detect_system_info() -> dict[str, Any]:
    cpu_model = "unknown"
    flags: set[str] = set()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") and cpu_model == "unknown":
                cpu_model = line.split(":", 1)[1].strip()
            elif line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].split())
    except OSError:
        pass

    mem_gib = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                mem_gib = int(line.split()[1]) / (1024.0 * 1024.0)
                break
    except OSError:
        pass

    avx512_req = {
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512_vnni",
        "avx512vbmi",
        "avx512_vpopcntdq",
    }
    avx512_flags = sorted(f for f in flags if f.startswith("avx512"))
    return {
        "cpu_model": cpu_model,
        "cpus": os.cpu_count() or 1,
        "mem_gib": round(mem_gib, 2),
        "has_avx2": "avx2" in flags,
        "has_avx512": avx512_req.issubset(flags),
        "avx512_flags": avx512_flags,
        "target_march": os.environ.get("ARCFLARE_MARCH", "native"),
    }


def count_zmm_instructions(binary_path: Path | None) -> int | None:
    if binary_path is None or not binary_path.exists() or not shutil.which("objdump"):
        return None
    try:
        proc = subprocess.run(
            ["objdump", "-d", "--no-show-raw-insn", str(binary_path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            return None
        return sum(1 for line in proc.stdout.splitlines() if "zmm" in line)
    except Exception:
        return None


def find_module_zmm(mod: Any) -> int | None:
    """Count AVX-512 zmm instructions across compiled .so extensions inside an imported module."""
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
        return None
    p = Path(mod_file)
    candidates: list[Path] = [p] if p.suffix == ".so" else sorted(p.parent.rglob("*.so"))
    if not candidates:
        return None
    totals = [c for path in candidates if (c := count_zmm_instructions(path)) is not None]
    return sum(totals) if totals else None


def safe_pkg_version(dist_name: str, mod: Any = None, default: str = "unknown") -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return str(getattr(mod, "__version__", default)) if mod is not None else default


def allowed_cores() -> list[int]:
    try:
        cores = sorted(os.sched_getaffinity(0))
        if cores:
            return cores
    except OSError:
        pass
    return list(range(os.cpu_count() or 1))


def set_affinity_safe(cores: set[int]) -> None:
    try:
        os.sched_setaffinity(0, cores)
    except OSError:
        pass


def get_rss_mb() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def compute_recall_annb(
    train: np.ndarray,
    test: np.ndarray,
    gt_dist: np.ndarray,
    res_ids: np.ndarray,
    k: int,
    is_angular: bool,
    eps: float = 1e-3,
) -> float:
    """Exact ANN-Benchmarks epsilon recall@k matching bench_scann.py & bench_ngtqg.py."""
    nq = len(test)
    thr = gt_dist[:, k - 1].astype(np.float64) + eps
    if is_angular:
        tn = np.linalg.norm(train, axis=1, keepdims=True)
        tn[tn == 0] = 1.0
        tr_n = train / tn
        qn = np.linalg.norm(test, axis=1, keepdims=True)
        qn[qn == 0] = 1.0
        te_n = test / qn
        total = 0.0
        for qi in range(nq):
            ids = res_ids[qi][:k]
            valid = [int(i) for i in ids if 0 <= int(i) < len(train)]
            if not valid:
                continue
            dots = np.dot(tr_n[valid], te_n[qi])
            dists = 1.0 - dots
            total += float(np.sum(dists <= thr[qi])) / k
        return total / nq

    total = 0.0
    for qi in range(nq):
        ids = res_ids[qi][:k]
        valid = [int(i) for i in ids if 0 <= int(i) < len(train)]
        if not valid:
            continue
        diff = train[valid] - test[qi]
        dists = np.sqrt(np.sum(diff * diff, axis=1))
        total += float(np.sum(dists <= thr[qi])) / k
    return total / nq


def ensure_dataset_hdf5(ds_name: str, cfg: dict[str, Any], data_dir: Path, work_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / cfg["hdf5"]
    if not raw_path.exists():
        url = f"{ANNB_BASE_URL}/{cfg['hdf5']}"
        tmp_path = data_dir / f".{cfg['hdf5']}.tmp.{os.getpid()}"
        print(f"[Data] Downloading {url} -> {raw_path}", flush=True)
        try:
            if shutil.which("curl"):
                subprocess.run(
                    ["curl", "-fsSL", "--retry", "3", "-o", str(tmp_path), url], check=True
                )
                os.replace(tmp_path, raw_path)
            else:
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
                        with (
                            urllib.request.urlopen(req, timeout=120) as resp,
                            open(tmp_path, "wb") as out_f,
                        ):
                            shutil.copyfileobj(resp, out_f)
                        os.replace(tmp_path, raw_path)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(f"Failed downloading {url}: {exc}") from exc

    if cfg.get("fix_glove100"):
        with h5py.File(raw_path, "r") as f:
            stored_d = float(f["distances"][0, 0])
            nbr0 = int(f["neighbors"][0, 0])
            tr0 = np.asarray(f["train"][nbr0], dtype=np.float64)
            q0 = np.asarray(f["test"][0], dtype=np.float64)
        denom = float(np.linalg.norm(tr0) * np.linalg.norm(q0))
        ang_1mcos = 1.0 - (float(np.dot(tr0, q0)) / denom if denom > 0.0 else 0.0)
        if abs((stored_d * stored_d) * 0.5 - ang_1mcos) < abs(stored_d - ang_1mcos):
            fixed_path = work_dir / "glove-100-angular-annbfix.hdf5"
            if not fixed_path.exists():
                fixed_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_fixed = fixed_path.with_suffix(".tmp")
                shutil.copy2(raw_path, tmp_fixed)
                with h5py.File(tmp_fixed, "r+") as f:
                    d = np.array(f["distances"][:], dtype=np.float32)
                    f["distances"][:] = (d * d) * 0.5
                os.replace(tmp_fixed, fixed_path)
                print(
                    f"[Data] Applied glove-100-angular GT fix (d^2/2) -> {fixed_path}", flush=True
                )
            return fixed_path
        print(
            f"[Data] {raw_path} already stores 1-cos GT (dist[0,0]={stored_d:.6f}); using verbatim",
            flush=True,
        )
    return raw_path


def make_arcflare_pos(
    k: int = 10,
    np_: int = 16,
    ef: int = 64,
    ncs: int = 128,
    psm: int = 24,
    threads: int = 1,
    beam_mode: str = "auto",
    scan_reorder: int = -1,
    rpqm: int = 0,
    avq: float = -1.0,
    teps: float = -1.0,
) -> list[str]:
    vals = [
        k,
        np_,
        ef,
        ncs,
        psm,
        threads,
        beam_mode,
        0.0,
        scan_reorder,
        rpqm,
        avq,
        teps,
    ]
    return [str(v) for v in vals]


def run_arcflare_cmd(
    cli: Path,
    idx_dir: Path,
    hdf5_path: Path,
    extra_flags: list[str],
    pos_args: list[str],
    cores_spec: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[float, float]:
    cmd: list[str] = []
    if cores_spec:
        cmd.extend(["taskset", "-c", cores_spec])
    cmd.extend([str(cli), "bench"] + extra_flags + [str(idx_dir), str(hdf5_path)] + pos_args)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    txt = proc.stdout + "\n" + proc.stderr
    m_qps = re.search(r"agg_QPS\s*=\s*([0-9.]+)", txt)
    m_rec = re.search(r"recall_annb\s*=\s*([0-9.]+)", txt)
    # Note: `arcflare bench` returns rc=1 whenever recall < 0.99 (expected for lower-recall sweep points).
    if proc.returncode not in (0, 1) or not m_qps or not m_rec:
        raise RuntimeError(f"arcflare bench failed (rc={proc.returncode}):\n{txt[-1200:]}")
    return float(m_qps.group(1)), float(m_rec.group(1))


def build_hnsw_graft_if_needed(
    graft_bin: Path,
    idx_dir: Path,
    hdf5_path: Path,
    metric: str,
    nthr: int,
    hnsw_m: int = 32,
    ef_construction: int = 400,
    graft_reorder: str = "none",
) -> None:
    if (idx_dir / "mt_hnsw_upper.bin").exists():
        return
    import hnswlib

    with h5py.File(hdf5_path, "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)

    space = "cosine" if metric == "angular" else "l2"
    if space == "cosine":
        norms = np.linalg.norm(train, axis=1)
        zeros = norms == 0
        if np.any(zeros):
            train = train.copy()
            rng = np.random.default_rng(42)
            rz = rng.standard_normal((int(np.sum(zeros)), train.shape[1])).astype(np.float32)
            rz /= np.linalg.norm(rz, axis=1, keepdims=True)
            train[zeros] = rz

    n_pts, dim = train.shape
    hnsw_bin = idx_dir / "hnsw_level0.bin"
    p = hnswlib.Index(space=space, dim=dim)
    p.init_index(max_elements=n_pts, ef_construction=ef_construction, M=hnsw_m, random_seed=42)
    p.set_num_threads(nthr)
    p.add_items(train, np.arange(n_pts, dtype=np.int64))
    p.save_index(str(hnsw_bin))
    del train, p
    gc.collect()

    grafted_dir = idx_dir.with_name(idx_dir.name + ".grafting")
    if grafted_dir.exists():
        shutil.rmtree(grafted_dir)
    graft_cmd = [str(graft_bin), str(idx_dir), str(hnsw_bin), str(grafted_dir)]
    if graft_reorder and graft_reorder != "none":
        graft_cmd.append(graft_reorder)
    subprocess.run(graft_cmd, check=True)
    hnsw_bin.unlink(missing_ok=True)
    # Copy grafted files into idx_dir atomically enough for single-job scratch
    for item in grafted_dir.iterdir():
        shutil.move(str(item), str(idx_dir / item.name))
    grafted_dir.rmdir()


def benchmark_arcflare(
    ds_name: str,
    cfg: dict[str, Any],
    hdf5_path: Path,
    build_dir: Path,
    work_dir: Path,
    profile: str,
) -> dict[str, Any]:
    cli = build_dir / "cmd" / "arcflare"
    bidx = build_dir / "tests" / "build_index"
    graft = build_dir / "tests" / "graft_hnsw_graph"
    for bin_path in (cli, bidx, graft):
        if not bin_path.exists():
            raise FileNotFoundError(f"Missing ArcFlare binary: {bin_path}")

    af_cfg = cfg["af"]
    cores = allowed_cores()
    nthr = len(cores)
    single_core = str(cores[0])
    all_cores = ",".join(str(c) for c in cores)
    idx_dir = work_dir / "indices" / f"af-{ds_name}"
    idx_dir.mkdir(parents=True, exist_ok=True)

    mode = af_cfg["mode"]
    skip_vamana = mode in ("sq4u", "fp16_hs", "scantier_res")
    build_m = 0 if skip_vamana else af_cfg["M"]
    build_reorder = "none" if skip_vamana else af_cfg["reorder"]

    t_build0 = time.perf_counter()
    if not (idx_dir / "aqindex").exists():
        subprocess.run(
            [
                str(bidx),
                str(hdf5_path),
                str(idx_dir),
                str(build_m),
                str(af_cfg["K"]),
                str(af_cfg["alpha"]),
                af_cfg["metric"],
                build_reorder,
                "0",
                str(nthr),
                "50000",
            ],
            check=True,
        )

    if mode in ("sq4u", "fp16_hs"):
        hnsw_m = int(af_cfg.get("hnsw_m", 24 if af_cfg["M"] == 48 else 32))
        ef_con = int(af_cfg.get("ef_construction", 400))
        graft_reorder = str(af_cfg.get("graft_reorder", "none"))
        if af_cfg.get("hnsw_source", "native") == "hnswlib":
            build_hnsw_graft_if_needed(
                graft,
                idx_dir,
                hdf5_path,
                af_cfg["metric"],
                nthr,
                hnsw_m=hnsw_m,
                ef_construction=ef_con,
                graft_reorder=graft_reorder,
            )
        elif not (idx_dir / "mt_hnsw_upper.bin").exists():
            # Native HNSW construction (ArcFlare's own level-0 graph + upper layers); no hnswlib involved.
            subprocess.run(
                [
                    str(cli),
                    "hnsw-build",
                    str(idx_dir),
                    str(hnsw_m),
                    str(ef_con),
                    graft_reorder,
                    str(nthr),
                ],
                check=True,
            )
        if mode == "sq4u" and not (idx_dir / "mt_sq4u.bin").exists():
            pca_dim = int(af_cfg.get("pca_dim", 0))
            sq_cmd = [str(cli), "sq4u-build", str(idx_dir)] + (
                [f"--pca-dim={pca_dim}"] if pca_dim > 0 else []
            )
            subprocess.run(sq_cmd, check=True)
    elif mode == "scantier_res":
        marker = idx_dir / ".scantier_res_ready"
        retrain_k = int(af_cfg.get("retrain_k", af_cfg.get("K", 2048)))
        rpq_m = int(af_cfg.get("rpq_m", 50))
        if not marker.exists():
            proc = subprocess.run(
                [
                    str(cli),
                    "bench",
                    str(idx_dir),
                    str(hdf5_path),
                    f"--retrain-k={retrain_k}",
                    "--rpq-res=1",
                    f"--save-dir={idx_dir}",
                ]
                + make_arcflare_pos(
                    np_=50, ef=10, ncs=0, psm=0, threads=nthr, scan_reorder=100, rpqm=rpq_m, avq=0.2
                ),
                capture_output=True,
                text=True,
            )
            txt = proc.stdout + "\n" + proc.stderr
            if proc.returncode not in (0, 1) or "agg_QPS" not in txt:
                raise RuntimeError(
                    f"arcflare scantier_res retrain failed (rc={proc.returncode}):\n{txt[-1200:]}"
                )
            marker.write_text("ok\n", encoding="utf-8")

    build_s = time.perf_counter() - t_build0
    sweeps = af_cfg["sweeps_quick"] if profile == "quick" else af_cfg["sweeps_full"]
    rows: list[dict[str, Any]] = []
    rn_cfg = int(af_cfg.get("rerank_n", 0))
    use_pf2 = bool(int(af_cfg.get("pf2hop", 1)))

    for sw in sweeps:
        if mode == "sq4u":
            if isinstance(sw, (tuple, list)):
                ef = int(sw[0])
                rn = int(sw[1]) if len(sw) > 1 else rn_cfg
                teps = float(sw[2]) if len(sw) > 2 else -1.0
            else:
                ef, rn, teps = int(sw), rn_cfg, -1.0
            flags = (
                ["--hnsw-seed=1", "--sq4u=1"]
                + (["--pf2hop=1"] if use_pf2 else [])
                + ([f"--rerank-n={rn}"] if rn > 0 else [])
            )
            q1, rec = run_arcflare_cmd(
                cli,
                idx_dir,
                hdf5_path,
                flags,
                make_arcflare_pos(np_=1, ef=ef, threads=1, beam_mode="sq4u", teps=teps),
                single_core,
            )
            qb, _ = run_arcflare_cmd(
                cli,
                idx_dir,
                hdf5_path,
                flags,
                make_arcflare_pos(np_=1, ef=ef, threads=nthr, beam_mode="sq4u", teps=teps),
                all_cores,
            )
            label = (
                ("sq4u_hs_pf2" if use_pf2 else "sq4u_hs")
                + f" ef={ef}"
                + (f" rn={rn}" if rn > 0 else "")
                + (f" teps={teps:g}" if teps >= 0 else "")
            )
        elif mode == "fp16_hs":
            ef = int(sw)
            use_pd_sq8 = bool(int(af_cfg.get("perdim_sq8", 0)))
            flags = (
                ["--hnsw-seed=1"]
                + (["--perdim-sq8=1"] if use_pd_sq8 else [])
                + ([f"--rerank-n={rn_cfg}"] if (use_pd_sq8 and rn_cfg > 0) else [])
            )
            q1, rec = run_arcflare_cmd(
                cli,
                idx_dir,
                hdf5_path,
                flags,
                make_arcflare_pos(np_=1, ef=ef, ncs=64, psm=24, threads=1, beam_mode="fp16"),
                single_core,
            )
            qb, _ = run_arcflare_cmd(
                cli,
                idx_dir,
                hdf5_path,
                flags,
                make_arcflare_pos(np_=1, ef=ef, ncs=64, psm=24, threads=nthr, beam_mode="fp16"),
                all_cores,
            )
            label = (
                ("pdsq8_hs" if use_pd_sq8 else "fp16_hs")
                + f" ef={ef}"
                + (f" rn={rn_cfg}" if (use_pd_sq8 and rn_cfg > 0) else "")
            )
        elif mode == "scantier_res":
            np_v, sr_v = sw
            extra_env = (
                {"AF_SCAN_QBITS": str(af_cfg["scan_qbits"])} if "scan_qbits" in af_cfg else None
            )
            q1, rec = run_arcflare_cmd(
                cli,
                idx_dir,
                hdf5_path,
                [],
                make_arcflare_pos(np_=np_v, ef=10, ncs=0, psm=0, threads=1, scan_reorder=sr_v),
                single_core,
                extra_env,
            )
            qb, _ = run_arcflare_cmd(
                cli,
                idx_dir,
                hdf5_path,
                [],
                make_arcflare_pos(np_=np_v, ef=10, ncs=0, psm=0, threads=nthr, scan_reorder=sr_v),
                all_cores,
                extra_env,
            )
            label = f"scantier_res np={np_v} sr={sr_v}"
        else:
            raise ValueError(f"Unknown ArcFlare mode: {mode}")

        rows.append({"cfg": label, "recall_annb": rec, "qps_solo_1t": q1, "qps_batch": qb})
        print(
            f"[ArcFlare] {ds_name} {label} rec={rec:.4f} 1t={q1:.1f} b{nthr}={qb:.1f}", flush=True
        )

    git_ver = "unknown"
    try:
        git_ver = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parent.parent),
                "rev-parse",
                "--short",
                "HEAD",
            ],
            text=True,
        ).strip()
    except Exception:
        pass

    return {
        "version": git_ver,
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": count_zmm_instructions(cli),
        "rows": rows,
        "error": None,
    }


def _ngt_batch_worker(
    cid: int,
    core_id: int,
    n_procs: int,
    idx_path: str,
    max_edge: int,
    test_npy: str,
    k: int,
    sweeps: list[tuple[float, float]],
    start_bar: Any,
    end_bar: Any,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    set_affinity_safe({core_id})
    import ngtpy

    test = np.load(test_npy, mmap_mode="r")
    nq = len(test)
    s = (cid * nq) // n_procs
    e = ((cid + 1) * nq) // n_procs
    arr = np.ascontiguousarray(test[s:e])
    qidx = ngtpy.QuantizedIndex(idx_path, max_edge)
    qidx.set_with_distance(False)
    for rexp, eps in sweeps:
        qidx.set(epsilon=eps - 1.0, result_expansion=rexp)
        for qi in range(min(16, len(arr))):
            qidx.search(arr[qi], k)
        start_bar.wait()
        for qi in range(len(arr)):
            qidx.search(arr[qi], k)
        end_bar.wait()


def benchmark_ngtqg(
    ds_name: str,
    cfg: dict[str, Any],
    hdf5_path: Path,
    work_dir: Path,
    profile: str,
) -> dict[str, Any]:
    import ngtpy

    ngt_bin = shutil.which("ngt")
    qbg_bin = shutil.which("qbg")
    if not ngt_bin or not qbg_bin:
        raise FileNotFoundError(f"Missing NGT CLI binaries (ngt={ngt_bin}, qbg={qbg_bin})")

    cores = allowed_cores()
    nthr = len(cores)
    ncfg = cfg["ngt"]
    max_edge = 96

    ds_dir = work_dir / "indices" / f"ngtqg-{ds_name}"
    ds_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(hdf5_path, "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        gt_dist = np.ascontiguousarray(f["distances"][:], dtype=np.float32)

    if ncfg.get("norm_l2"):
        tn = np.linalg.norm(train, axis=1, keepdims=True)
        tn[tn == 0] = 1.0
        train = train / tn
        qn = np.linalg.norm(test, axis=1, keepdims=True)
        qn[qn == 0] = 1.0
        test = np.ascontiguousarray(test / qn)

    test_search = test
    if ncfg.get("replace_zeros"):
        test_search = test.copy()
        tn_s = np.linalg.norm(test_search, axis=1)
        z_s = tn_s == 0
        if np.any(z_s):
            rng = np.random.default_rng(43)
            rz = rng.standard_normal((int(np.sum(z_s)), test_search.shape[1])).astype(np.float32)
            rz /= np.linalg.norm(rz, axis=1, keepdims=True)
            test_search[z_s] = rz
        test_search = np.ascontiguousarray(test_search)

    test_npy = ds_dir / "test_queries.npy"
    np.save(test_npy, test_search)

    anng_e = int(ncfg["anng_edge"])
    anng_se = int(ncfg["anng_search_edge"])
    anng_eps = float(ncfg["anng_eps"])
    if profile == "quick" and len(train) > 200000:
        anng_e = min(anng_e, 20)
        anng_se = min(anng_se, 20)
        anng_eps = min(anng_eps, 0.05)

    anng = ds_dir / f"ANNG-{anng_e}"
    onng = ds_dir / f"ONNG-{anng_e}-64-120"
    build_env = {
        **os.environ,
        "OMP_NUM_THREADS": str(nthr),
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    t0 = time.perf_counter()
    if onng.exists() and not (onng / "obj").exists():
        shutil.rmtree(onng, ignore_errors=True)
    if not onng.exists():
        if not anng.exists():
            subprocess.check_call(
                [
                    ngt_bin,
                    "create",
                    "-it",
                    f"-p{nthr}",
                    "-b500",
                    "-ga",
                    "-of",
                    f"-D{ncfg['metric']}",
                    f"-d{train.shape[1]}",
                    f"-E{anng_e}",
                    f"-S{anng_se}",
                    f"-e{anng_eps}",
                    "-P0",
                    "-B30",
                    "-T4",
                    str(anng),
                ],
                env=build_env,
            )
            prep_code = ""
            if ncfg.get("norm_l2"):
                prep_code = "n = np.linalg.norm(train, axis=1, keepdims=True); n[n == 0] = 1.0; train = train / n; "
            elif ncfg.get("replace_zeros"):
                prep_code = (
                    "n = np.linalg.norm(train, axis=1); z = (n == 0); "
                    "rng = np.random.default_rng(42); "
                    "r = rng.standard_normal((int(np.sum(z)), train.shape[1])).astype(np.float32); "
                    "r /= np.linalg.norm(r, axis=1, keepdims=True); train[z] = r; "
                )
            helper = (
                "import h5py, numpy as np, ngtpy; "
                f"train = h5py.File({str(hdf5_path)!r}, 'r')['train'][:].astype(np.float32); "
                + prep_code
                + f"idx = ngtpy.Index(path={str(anng)!r}); "
                f"idx.batch_insert(train, num_threads={nthr}, debug=False); "
                "idx.save(); idx.close()"
            )
            subprocess.check_call([sys.executable, "-c", helper], env=build_env)
        subprocess.check_call(
            [ngt_bin, "reconstruct-graph", "-mS", "-E64", "-o64", "-i120", str(anng), str(onng)],
            env=build_env,
        )

    if not (onng / "qg").exists():
        subprocess.check_call(
            [qbg_bin, "create-qg", "-Q", str(ncfg["dsub"]), str(onng)], env=build_env
        )
        subprocess.check_call([qbg_bin, "build-qg", "-E", str(max_edge), str(onng)], env=build_env)
    build_s = time.perf_counter() - t0
    print(f"[NGT-QG] {ds_name} index ready in {build_s:.1f}s", flush=True)

    qidx = ngtpy.QuantizedIndex(str(onng), max_edge)
    qidx.set_with_distance(False)
    qidx.set(epsilon=NGT_SWEEPS[0][1] - 1.0, result_expansion=NGT_SWEEPS[0][0])
    qidx.search(test_search[0], _K)
    rss_mb = get_rss_mb()

    sweeps = NGT_SWEEPS[:6] if profile == "quick" else NGT_SWEEPS
    nq = len(test)
    solo_res: list[tuple[float, float, float, float]] = []

    set_affinity_safe({cores[0]})
    for rexp, eps in sweeps:
        qidx.set(epsilon=eps - 1.0, result_expansion=rexp)
        for qi in range(min(200, nq)):
            qidx.search(test_search[qi], _K)
        res = np.empty((nq, _K), dtype=np.int64)
        t_s = time.perf_counter()
        for qi in range(nq):
            ids = qidx.search(test_search[qi], _K)
            n_got = min(_K, len(ids))
            res[qi, :n_got] = ids[:n_got]
            if n_got < _K:
                res[qi, n_got:] = -1
        dt_1t = time.perf_counter() - t_s
        qps_1t = nq / dt_1t
        rec = compute_recall_annb(train, test, gt_dist, res, _K, ncfg["ang"])
        solo_res.append((rexp, eps, rec, qps_1t))
        print(
            f"[NGT-QG] {ds_name} [1t] re={rexp} eps={eps} rec={rec:.4f} 1t={qps_1t:.1f}", flush=True
        )
        if len(solo_res) >= 3 and (rec >= 0.9985 or dt_1t > 45.0):
            break

    active_sweeps = [(r, e) for r, e, _, _ in solo_res]
    set_affinity_safe(set(cores))
    del qidx, train, gt_dist

    mem_gib = detect_system_info()["mem_gib"]
    max_procs_ram = max(0, int((mem_gib * 1024.0 * 0.70) / max(rss_mb, 64.0)))
    batch_procs = min(nthr, max_procs_ram)
    b_list: list[float | None] = [None] * len(active_sweeps)

    if batch_procs >= 2:
        ctx = mp.get_context("spawn")
        start_bar = ctx.Barrier(batch_procs + 1)
        end_bar = ctx.Barrier(batch_procs + 1)
        procs = []
        for cid in range(batch_procs):
            p = ctx.Process(
                target=_ngt_batch_worker,
                args=(
                    cid,
                    cores[cid],
                    batch_procs,
                    str(onng),
                    max_edge,
                    str(test_npy),
                    _K,
                    active_sweeps,
                    start_bar,
                    end_bar,
                ),
            )
            p.start()
            procs.append(p)
        b_list = []
        for rexp, eps in active_sweeps:
            start_bar.wait()
            t_b0 = time.perf_counter()
            end_bar.wait()
            qps_b = nq / (time.perf_counter() - t_b0)
            b_list.append(qps_b)
            print(
                f"[NGT-QG] {ds_name} [b{batch_procs}] re={rexp} eps={eps} qps={qps_b:.1f}",
                flush=True,
            )
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
    else:
        print(
            f"[NGT-QG] {ds_name} batch skipped (single-proc RSS={rss_mb:.0f} MiB, RAM={mem_gib:.1f} GiB)",
            flush=True,
        )

    rows = [
        {
            "cfg": f"re={rexp} eps={eps}",
            "recall_annb": rec,
            "qps_solo_1t": qps_1t,
            "qps_batch": b_list[i],
        }
        for i, (rexp, eps, rec, qps_1t) in enumerate(solo_res)
    ]

    ver = "2.8.3"
    try:
        out = subprocess.check_output([ngt_bin, "--version"], text=True, stderr=subprocess.STDOUT)
        m = re.search(r"([0-9]+\.[0-9]+\.[0-9]+)", out)
        if m:
            ver = m.group(1)
    except Exception:
        pass

    libngt_candidates = [Path("/usr/local/lib/libngt.so"), Path("/usr/local/lib64/libngt.so")]
    libngt_path = next((p.resolve() for p in libngt_candidates if p.exists()), None)

    return {
        "version": ver,
        "build_s": round(build_s, 2),
        "batch_threads": batch_procs if batch_procs >= 2 else None,
        "zmm_count": count_zmm_instructions(libngt_path),
        "rows": rows,
        "error": None,
    }


def benchmark_scann(
    ds_name: str,
    cfg: dict[str, Any],
    hdf5_path: Path,
    profile: str,
) -> dict[str, Any]:
    import scann

    cores = allowed_cores()
    nthr = len(cores)
    sc_cfg = cfg["scann"]

    with h5py.File(hdf5_path, "r") as f:
        train = f["train"][:].astype(np.float32)
        test = f["test"][:].astype(np.float32)
        gt_dist = f["distances"][:].astype(np.float32)

    X = train.copy()
    if sc_cfg["dist"] == "dot_product":
        spherical = True
        norms = np.linalg.norm(X, axis=1)
        X[norms == 0] = 1.0 / np.sqrt(X.shape[1])
        X /= np.linalg.norm(X, axis=1)[:, np.newaxis]
        tq = test.copy()
        tnorms = np.linalg.norm(tq, axis=1)
        tq[tnorms == 0] = 1.0 / np.sqrt(tq.shape[1])
        tq /= np.linalg.norm(tq, axis=1)[:, np.newaxis]
    else:
        spherical = False
        tq = test

    t0 = time.perf_counter()
    searcher = (
        scann.scann_ops_pybind.builder(X, _K, sc_cfg["dist"])
        .tree(
            sc_cfg["n_leaves"],
            1,
            training_sample_size=len(X),
            spherical=spherical,
            quantize_centroids=True,
        )
        .score_ah(sc_cfg["dpb"], anisotropic_quantization_threshold=sc_cfg["avq"])
        .reorder(1)
        .build()
    )
    build_s = time.perf_counter() - t0
    print(f"[SCaNN] {ds_name} build_s={build_s:.2f}", flush=True)

    sweeps = (
        sc_cfg.get("sweeps_quick", sc_cfg["sweeps"][:4]) if profile == "quick" else sc_cfg["sweeps"]
    )
    nq = len(tq)
    rows: list[dict[str, Any]] = []

    for leaves, reorder in sweeps:
        set_affinity_safe({cores[0]})
        for qi in range(min(200, nq)):
            searcher.search(tq[qi], _K, reorder, leaves)
        res = np.full((nq, _K), -1, dtype=np.int64)
        t_1 = time.perf_counter()
        for qi in range(nq):
            ids, _ = searcher.search(tq[qi], _K, reorder, leaves)
            n_got = min(_K, len(ids))
            res[qi, :n_got] = ids[:n_got]
        qps_1t = nq / (time.perf_counter() - t_1)
        rec = compute_recall_annb(train, test, gt_dist, res, _K, sc_cfg["angular"])

        set_affinity_safe(set(cores))
        for _ in range(2):
            searcher.search_batched_parallel(tq[: min(500, nq)], _K, reorder, leaves)
        t_b = time.perf_counter()
        searcher.search_batched_parallel(tq, _K, reorder, leaves)
        qps_b = nq / (time.perf_counter() - t_b)

        rows.append(
            {
                "cfg": f"L={leaves} R={reorder}",
                "recall_annb": rec,
                "qps_solo_1t": qps_1t,
                "qps_batch": qps_b,
            }
        )
        print(
            f"[SCaNN] {ds_name} L={leaves} R={reorder} rec={rec:.4f} 1t={qps_1t:.1f} b{nthr}={qps_b:.1f}",
            flush=True,
        )

    return {
        "version": getattr(scann, "__version__", "1.4.2"),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "rows": rows,
        "error": None,
    }


def _load_dense_dataset(
    hdf5_path: Path, normalize_unit: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(hdf5_path, "r") as f:
        train = np.ascontiguousarray(f["train"][:], dtype=np.float32)
        test = np.ascontiguousarray(f["test"][:], dtype=np.float32)
        gt_dist = np.ascontiguousarray(f["distances"][:], dtype=np.float32)

    if not normalize_unit:
        return train, test, gt_dist, train, test

    def _unit_norm(arr: np.ndarray, seed: int) -> np.ndarray:
        out = arr.copy()
        norms = np.linalg.norm(out, axis=1)
        zeros = norms == 0
        if np.any(zeros):
            rng = np.random.default_rng(seed)
            rz = rng.standard_normal((int(np.sum(zeros)), out.shape[1])).astype(np.float32)
            rz /= np.linalg.norm(rz, axis=1, keepdims=True)
            out[zeros] = rz
            norms = np.linalg.norm(out, axis=1)
        out /= norms[:, np.newaxis]
        return np.ascontiguousarray(out, dtype=np.float32)

    return train, test, gt_dist, _unit_norm(train, 42), _unit_norm(test, 43)


def _eval_inproc_sweeps(
    tag: str,
    ds_name: str,
    sweeps: list[int],
    cores: list[int],
    train: np.ndarray,
    test: np.ndarray,
    tq: np.ndarray,
    gt_dist: np.ndarray,
    is_angular: bool,
    set_ef_fn: Callable[[int], None],
    search_1t_fn: Callable[[np.ndarray], Any],
    search_batch_fn: Callable[[np.ndarray, int], Any],
    prep_1t_fn: Callable[[], None] | None = None,
    prep_batch_fn: Callable[[int], None] | None = None,
) -> list[dict[str, Any]]:
    nthr = len(cores)
    nq = len(tq)
    rows: list[dict[str, Any]] = []
    for ef in sweeps:
        set_ef_fn(ef)
        set_affinity_safe({cores[0]})
        if prep_1t_fn:
            prep_1t_fn()
        for qi in range(min(200, nq)):
            search_1t_fn(tq[qi])
        res = np.full((nq, _K), -1, dtype=np.int64)
        t_1 = time.perf_counter()
        for qi in range(nq):
            ids = np.asarray(search_1t_fn(tq[qi]), dtype=np.int64).reshape(-1)
            n_got = min(_K, len(ids))
            res[qi, :n_got] = ids[:n_got]
        dt_1 = time.perf_counter() - t_1
        qps_1t = nq / dt_1
        rec = compute_recall_annb(train, test, gt_dist, res, _K, is_angular)

        set_affinity_safe(set(cores))
        if prep_batch_fn:
            prep_batch_fn(nthr)
        warm = tq[: min(500, nq)]
        search_batch_fn(warm, nthr)
        t_b = time.perf_counter()
        search_batch_fn(tq, nthr)
        qps_b = nq / (time.perf_counter() - t_b)

        rows.append(
            {"cfg": f"ef={ef}", "recall_annb": rec, "qps_solo_1t": qps_1t, "qps_batch": qps_b}
        )
        print(
            f"[{tag}] {ds_name} ef={ef} rec={rec:.4f} 1t={qps_1t:.1f} b{nthr}={qps_b:.1f}",
            flush=True,
        )
        if len(rows) >= 3 and (rec >= 0.9985 or dt_1 > 45.0):
            break
    return rows


def _ef_list(profile: str) -> list[int]:
    return (
        [16, 32, 64, 128, 256, 512]
        if profile == "quick"
        else [12, 20, 32, 48, 64, 96, 128, 192, 256, 384, 512]
    )


def benchmark_glass(
    ds_name: str, cfg: dict[str, Any], hdf5_path: Path, profile: str
) -> dict[str, Any]:
    import glass

    cores = allowed_cores()
    nthr = len(cores)
    is_ang = bool(cfg["angular"])
    metric = "IP" if is_ang else "L2"
    train, test, gt_dist, X, tq = _load_dense_dataset(hdf5_path, normalize_unit=is_ang)

    t0 = time.perf_counter()
    glass.set_num_threads(nthr)
    graph = glass.Index("HNSW", metric, "FP32", 32, 200).build(X)
    searcher = glass.Searcher(graph, X, metric, "SQ8U", "FP16")
    searcher.optimize(nthr)
    build_s = time.perf_counter() - t0
    print(f"[Glass] {ds_name} build_s={build_s:.2f}", flush=True)

    rows = _eval_inproc_sweeps(
        "Glass",
        ds_name,
        _ef_list(profile),
        cores,
        train,
        test,
        tq,
        gt_dist,
        is_ang,
        set_ef_fn=searcher.set_ef,
        search_1t_fn=lambda q: searcher.search(q, _K)[0],
        search_batch_fn=lambda qs, t: searcher.batch_search(qs, _K, num_threads=t)[0],
        prep_1t_fn=lambda: glass.set_num_threads(1),
        prep_batch_fn=glass.set_num_threads,
    )
    return {
        "version": safe_pkg_version("glass", glass, "2.1.0"),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": find_module_zmm(glass),
        "rows": rows,
        "error": None,
    }


def benchmark_usearch(
    ds_name: str, cfg: dict[str, Any], hdf5_path: Path, profile: str
) -> dict[str, Any]:
    import usearch
    from usearch.index import Index

    cores = allowed_cores()
    nthr = len(cores)
    is_ang = bool(cfg["angular"])
    metric = "cos" if is_ang else "l2sq"
    train, test, gt_dist, X, tq = _load_dense_dataset(hdf5_path, normalize_unit=is_ang)

    t0 = time.perf_counter()
    idx = Index(ndim=X.shape[1], metric=metric, dtype="f16", connectivity=32, expansion_add=200)
    idx.add(np.arange(len(X), dtype=np.uint64), X, threads=nthr)
    build_s = time.perf_counter() - t0
    print(f"[USearch] {ds_name} build_s={build_s:.2f}", flush=True)

    def _set_ef(ef: int) -> None:
        idx.expansion_search = ef

    rows = _eval_inproc_sweeps(
        "USearch",
        ds_name,
        _ef_list(profile),
        cores,
        train,
        test,
        tq,
        gt_dist,
        is_ang,
        set_ef_fn=_set_ef,
        search_1t_fn=lambda q: idx.search(q, _K, threads=1).keys,
        search_batch_fn=lambda qs, t: idx.search(qs, _K, threads=t).keys,
    )
    return {
        "version": safe_pkg_version("usearch", usearch),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": find_module_zmm(usearch),
        "rows": rows,
        "error": None,
    }


def benchmark_faiss_hnsw(
    ds_name: str, cfg: dict[str, Any], hdf5_path: Path, profile: str
) -> dict[str, Any]:
    import faiss

    cores = allowed_cores()
    nthr = len(cores)
    is_ang = bool(cfg["angular"])
    metric = faiss.METRIC_INNER_PRODUCT if is_ang else faiss.METRIC_L2
    train, test, gt_dist, X, tq = _load_dense_dataset(hdf5_path, normalize_unit=is_ang)

    t0 = time.perf_counter()
    faiss.omp_set_num_threads(nthr)
    idx = faiss.IndexHNSWFlat(X.shape[1], 32, metric)
    idx.hnsw.efConstruction = 200
    idx.add(X)
    build_s = time.perf_counter() - t0
    print(f"[FAISS-HNSW] {ds_name} build_s={build_s:.2f}", flush=True)

    def _set_ef(ef: int) -> None:
        idx.hnsw.efSearch = ef

    rows = _eval_inproc_sweeps(
        "FAISS-HNSW",
        ds_name,
        _ef_list(profile),
        cores,
        train,
        test,
        tq,
        gt_dist,
        is_ang,
        set_ef_fn=_set_ef,
        search_1t_fn=lambda q: idx.search(q.reshape(1, -1), _K)[1][0],
        search_batch_fn=lambda qs, _: idx.search(qs, _K)[1],
        prep_1t_fn=lambda: faiss.omp_set_num_threads(1),
        prep_batch_fn=faiss.omp_set_num_threads,
    )
    return {
        "version": safe_pkg_version("faiss-cpu", faiss),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": find_module_zmm(faiss),
        "rows": rows,
        "error": None,
    }


def benchmark_hnswlib(
    ds_name: str, cfg: dict[str, Any], hdf5_path: Path, profile: str
) -> dict[str, Any]:
    import hnswlib

    cores = allowed_cores()
    nthr = len(cores)
    is_ang = bool(cfg["angular"])
    space = "cosine" if is_ang else "l2"
    train, test, gt_dist, X, tq = _load_dense_dataset(hdf5_path, normalize_unit=is_ang)

    t0 = time.perf_counter()
    p = hnswlib.Index(space=space, dim=X.shape[1])
    p.init_index(max_elements=len(X), ef_construction=200, M=32, random_seed=42)
    p.set_num_threads(nthr)
    p.add_items(X, np.arange(len(X), dtype=np.int64))
    build_s = time.perf_counter() - t0
    print(f"[HNSWlib] {ds_name} build_s={build_s:.2f}", flush=True)

    rows = _eval_inproc_sweeps(
        "HNSWlib",
        ds_name,
        _ef_list(profile),
        cores,
        train,
        test,
        tq,
        gt_dist,
        is_ang,
        set_ef_fn=p.set_ef,
        search_1t_fn=lambda q: p.knn_query(q, k=_K)[0],
        search_batch_fn=lambda qs, _: p.knn_query(qs, k=_K)[0],
        prep_1t_fn=lambda: p.set_num_threads(1),
        prep_batch_fn=p.set_num_threads,
    )
    return {
        "version": safe_pkg_version("hnswlib", hnswlib),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": find_module_zmm(hnswlib),
        "rows": rows,
        "error": None,
    }


def _parse_set_results(output: str) -> dict[int, tuple[float, float]]:
    by_ef: dict[int, tuple[float, float]] = {}
    for m in re.finditer(r"RESULT\s+ef=(\d+)\b.*?recall_annb=([0-9.]+)\s+qps=([0-9.]+)", output):
        by_ef[int(m.group(1))] = (float(m.group(2)), float(m.group(3)))
    return by_ef


def benchmark_arcflare_jaccard(
    ds_name: str,
    cfg: dict[str, Any],
    hdf5_path: Path,
    build_dir: Path,
    work_dir: Path,
    profile: str,
) -> dict[str, Any]:
    bench_set = build_dir / "tests" / "bench_set_index"
    if not bench_set.exists():
        raise FileNotFoundError(f"Missing ArcFlare set benchmark binary: {bench_set}")

    af_cfg = cfg["af"]
    cores = allowed_cores()
    nthr = len(cores)
    single_core = str(cores[0])
    all_cores = ",".join(str(c) for c in cores)
    cache_dir = work_dir / "indices" / f"af-{ds_name}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    efs = af_cfg["sweeps_quick"] if profile == "quick" else af_cfg["sweeps_full"]
    ef_csv = ",".join(str(e) for e in efs)

    base_args = [
        str(bench_set),
        str(hdf5_path),
        f"--R={af_cfg['R']}",
        f"--nnk={af_cfg['nnk']}",
        f"--alpha={af_cfg['alpha']}",
        f"--sig={af_cfg['sig']}",
        f"--landmark={af_cfg['landmark']}",
        f"--nt={nthr}",
        f"--k={_K}",
        f"--ef={ef_csv}",
        "--min_s=2",
        f"--cache={cache_dir}",
    ]
    pb = subprocess.run(
        ["taskset", "-c", all_cores] + base_args + [f"--threads={nthr}"],
        capture_output=True,
        text=True,
        check=True,
    )
    p1 = subprocess.run(
        ["taskset", "-c", single_core] + base_args + ["--threads=1"],
        capture_output=True,
        text=True,
        check=True,
    )
    m_build = re.search(r"\[build\]\s+\S+\s+([0-9.]+)s", pb.stderr) or re.search(
        r"\[build\]\s+\S+\s+([0-9.]+)s", p1.stderr
    )
    build_s = float(m_build.group(1)) if m_build else 0.0

    r1 = _parse_set_results(p1.stdout)
    rb = _parse_set_results(pb.stdout)
    rows: list[dict[str, Any]] = []
    for ef in efs:
        if ef not in r1 or ef not in rb:
            raise RuntimeError(f"Missing bench_set_index RESULT for ef={ef}")
        rec, q1 = r1[ef]
        _, qb = rb[ef]
        rows.append(
            {"cfg": f"SetIndex ef={ef}", "recall_annb": rec, "qps_solo_1t": q1, "qps_batch": qb}
        )
        print(
            f"[ArcFlare-Set] {ds_name} ef={ef} rec={rec:.4f} 1t={q1:.1f} b{nthr}={qb:.1f}",
            flush=True,
        )

    git_ver = "unknown"
    try:
        git_ver = subprocess.check_output(
            [
                "git",
                "-C",
                str(Path(__file__).resolve().parent.parent),
                "rev-parse",
                "--short",
                "HEAD",
            ],
            text=True,
        ).strip()
    except Exception:
        pass

    return {
        "version": git_ver,
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": count_zmm_instructions(bench_set),
        "rows": rows,
        "error": None,
    }


def benchmark_nmslib_jaccard(
    ds_name: str, cfg: dict[str, Any], hdf5_path: Path, profile: str
) -> dict[str, Any]:
    import nmslib

    cores = allowed_cores()
    nthr = len(cores)
    with h5py.File(hdf5_path, "r") as f:
        tr_flat = f["train"][:]
        tr_sz = f["size_train"][:]
        te_flat = f["test"][:]
        te_sz = f["size_test"][:]
        gt_dist = f["distances"][:].astype(np.float32)

    def _unpack_csr(flat: np.ndarray, sizes: np.ndarray) -> tuple[list[str], list[frozenset[int]]]:
        off = np.concatenate(([0], np.cumsum(sizes, dtype=np.int64)))
        strs: list[str] = []
        sets: list[frozenset[int]] = []
        for i in range(len(sizes)):
            sl = flat[off[i] : off[i + 1]]
            strs.append(" ".join(str(int(x)) for x in sl))
            sets.append(frozenset(int(x) for x in sl))
        return strs, sets

    tr_strs, tr_sets = _unpack_csr(tr_flat, tr_sz)
    te_strs, te_sets = _unpack_csr(te_flat, te_sz)

    t0 = time.perf_counter()
    idx = nmslib.init(
        method="hnsw", space="jaccard_sparse", data_type=nmslib.DataType.OBJECT_AS_STRING
    )
    idx.addDataPointBatch(tr_strs)
    idx.createIndex(
        {"M": 32, "efConstruction": 200, "indexThreadQty": nthr, "post": 0}, print_progress=False
    )
    build_s = time.perf_counter() - t0
    print(f"[NMSLIB] {ds_name} build_s={build_s:.2f}", flush=True)

    sweeps = (
        [16, 32, 64, 128, 256, 512] if profile == "quick" else [12, 24, 48, 96, 160, 256, 384, 512]
    )
    nq = len(te_strs)
    rows: list[dict[str, Any]] = []
    for ef in sweeps:
        idx.setQueryTimeParams([f"efSearch={ef}"])
        set_affinity_safe({cores[0]})
        for qi in range(min(200, nq)):
            idx.knnQuery(te_strs[qi], k=_K)
        res_ids: list[Any] = []
        t_1 = time.perf_counter()
        for qi in range(nq):
            ids, _ = idx.knnQuery(te_strs[qi], k=_K)
            res_ids.append(ids)
        qps_1t = nq / (time.perf_counter() - t_1)

        hits = 0
        for qi, ids in enumerate(res_ids):
            thr = float(gt_dist[qi, _K - 1]) + 1e-3
            qset = te_sets[qi]
            for doc_id in ids[:_K]:
                aset = tr_sets[int(doc_id)]
                u = len(qset | aset)
                d = 1.0 - (len(qset & aset) / u if u else 0.0)
                if d <= thr:
                    hits += 1
        rec = hits / (nq * _K)

        set_affinity_safe(set(cores))
        idx.knnQueryBatch(te_strs[: min(500, nq)], k=_K, num_threads=nthr)
        t_b = time.perf_counter()
        idx.knnQueryBatch(te_strs, k=_K, num_threads=nthr)
        qps_b = nq / (time.perf_counter() - t_b)

        rows.append(
            {"cfg": f"ef={ef}", "recall_annb": rec, "qps_solo_1t": qps_1t, "qps_batch": qps_b}
        )
        print(
            f"[NMSLIB] {ds_name} ef={ef} rec={rec:.4f} 1t={qps_1t:.1f} b{nthr}={qps_b:.1f}",
            flush=True,
        )
        if len(rows) >= 3 and rec >= 0.9985:
            break

    return {
        "version": safe_pkg_version("nmslib", nmslib),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "zmm_count": find_module_zmm(nmslib),
        "rows": rows,
        "error": None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ANN-Benchmarks comparison on one dataset.")
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--engines", default="arcflare,ngt-qg,scann")
    ap.add_argument("--profile", default="full", choices=["quick", "full"])
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    cfg = DATASETS[args.dataset]
    engines = [e.strip().lower() for e in args.engines.split(",") if e.strip()]
    build_dir = Path(args.build_dir).resolve()
    data_dir = Path(args.data_dir).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    hdf5_path = ensure_dataset_hdf5(args.dataset, cfg, data_dir, work_dir)
    is_set = bool(cfg.get("is_set"))
    result: dict[str, Any] = {
        "dataset": args.dataset,
        "metric": cfg["metric"],
        "shape": cfg["shape"],
        "profile": args.profile,
        "system": detect_system_info(),
        "engines": {},
    }

    for eng in engines:
        try:
            if is_set and eng not in ("arcflare", "nmslib"):
                result["engines"][eng] = {
                    "skipped": True,
                    "version": None,
                    "build_s": None,
                    "batch_threads": None,
                    "rows": [],
                    "error": None,
                }
                continue
            if not is_set and eng == "nmslib":
                result["engines"][eng] = {
                    "skipped": True,
                    "version": None,
                    "build_s": None,
                    "batch_threads": None,
                    "rows": [],
                    "error": None,
                }
                continue

            if eng == "arcflare":
                result["engines"][eng] = (
                    benchmark_arcflare_jaccard(
                        args.dataset, cfg, hdf5_path, build_dir, work_dir, args.profile
                    )
                    if is_set
                    else benchmark_arcflare(
                        args.dataset, cfg, hdf5_path, build_dir, work_dir, args.profile
                    )
                )
            elif eng == "ngt-qg":
                result["engines"][eng] = benchmark_ngtqg(
                    args.dataset, cfg, hdf5_path, work_dir, args.profile
                )
            elif eng == "scann":
                result["engines"][eng] = benchmark_scann(args.dataset, cfg, hdf5_path, args.profile)
            elif eng == "glass":
                result["engines"][eng] = benchmark_glass(args.dataset, cfg, hdf5_path, args.profile)
            elif eng == "usearch":
                result["engines"][eng] = benchmark_usearch(
                    args.dataset, cfg, hdf5_path, args.profile
                )
            elif eng == "faiss-hnsw":
                result["engines"][eng] = benchmark_faiss_hnsw(
                    args.dataset, cfg, hdf5_path, args.profile
                )
            elif eng == "hnswlib":
                result["engines"][eng] = benchmark_hnswlib(
                    args.dataset, cfg, hdf5_path, args.profile
                )
            elif eng == "nmslib":
                result["engines"][eng] = benchmark_nmslib_jaccard(
                    args.dataset, cfg, hdf5_path, args.profile
                )
            else:
                raise ValueError(f"Unknown engine: {eng}")
        except Exception as exc:
            print(
                f"[ERROR] engine={eng} dataset={args.dataset}: {exc}", file=sys.stderr, flush=True
            )
            result["engines"][eng] = {
                "version": None,
                "build_s": None,
                "batch_threads": None,
                "rows": [],
                "error": str(exc),
            }

    out_json = Path(args.out_json)
    out_md = Path(args.out_md)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    _, md_text = build_summary([result])
    out_md.write_text(md_text, encoding="utf-8")
    print(f"[DONE] wrote {out_json} and {out_md}", flush=True)

    if "arcflare" in result["engines"] and result["engines"]["arcflare"].get("error"):
        return 1
    non_skipped = [v for v in result["engines"].values() if not v.get("skipped")]
    if non_skipped and all(v.get("error") for v in non_skipped):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
