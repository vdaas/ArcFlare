#!/usr/bin/env python3
"""Self-contained CI benchmark runner comparing ArcFlare, NGT-QG, and SCaNN on identical hardware & recall_annb."""
import argparse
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
from typing import Any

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
        "ngt": {"metric": "2", "ang": False, "dsub": 2, "anng_edge": 100, "anng_search_edge": 40, "anng_eps": 0.1},
        "scann": {"dist": "squared_l2", "angular": False, "n_leaves": 300, "avq": 0.2, "dpb": 4,
                  "sweeps": [(4, 40), (6, 60), (10, 100), (15, 160), (25, 250), (40, 400)]},
        "af": {"mode": "sq4u", "M": 64, "K": 256, "alpha": 1.4, "metric": "l2", "reorder": "gorder",
               "sweeps_quick": [8, 12, 16, 24, 48, 96], "sweeps_full": [8, 12, 16, 24, 32, 48, 64, 96, 128]},
    },
    "lastfm-64-dot": {
        "hdf5": "lastfm-64-dot.hdf5",
        "metric": "dot (65D angular transform)",
        "angular": True,
        "shape": "292K x 65D",
        "ngt": {"metric": "2", "ang": True, "norm_l2": True, "dsub": 1, "anng_edge": 64, "anng_search_edge": 30, "anng_eps": 0.08},
        "scann": {"dist": "dot_product", "angular": True, "n_leaves": 1000, "avq": 0.2, "dpb": 1,
                  "sweeps": [(30, 120), (60, 200), (120, 400), (200, 700), (350, 1200), (600, 2000)]},
        "af": {"mode": "fp16_hs", "M": 64, "K": 256, "alpha": 1.4, "metric": "angular", "reorder": "gorder",
               "sweeps_quick": [24, 48, 80, 140], "sweeps_full": [20, 36, 60, 100, 160, 260]},
    },
    "nytimes-256-angular": {
        "hdf5": "nytimes-256-angular.hdf5",
        "metric": "angular",
        "angular": True,
        "shape": "290K x 256D",
        "ngt": {"metric": "E", "ang": True, "replace_zeros": True, "dsub": 2, "anng_edge": 20, "anng_search_edge": 20, "anng_eps": 0.05},
        "scann": {"dist": "dot_product", "angular": True, "n_leaves": 2000, "avq": 0.2, "dpb": 2,
                  "sweeps": [(120, 400), (220, 700), (400, 1200), (700, 2000), (1000, 3000), (1400, 4500)]},
        "af": {"mode": "sq4u", "M": 64, "K": 256, "alpha": 1.4, "metric": "angular", "reorder": "gorder",
               "sweeps_quick": [64, 160, 320, 700, 1300], "sweeps_full": [48, 64, 128, 220, 480, 900, 1300]},
    },
    "sift-128-euclidean": {
        "hdf5": "sift-128-euclidean.hdf5",
        "metric": "euclidean",
        "angular": False,
        "shape": "1M x 128D",
        "ngt": {"metric": "2", "ang": False, "dsub": 2, "anng_edge": 100, "anng_search_edge": 40, "anng_eps": 0.1},
        "scann": {"dist": "squared_l2", "angular": False, "n_leaves": 600, "avq": 0.2, "dpb": 2,
                  "sweeps": [(9, 78), (16, 120), (30, 180), (50, 360), (70, 500), (100, 800)]},
        "af": {"mode": "sq4u", "M": 64, "K": 256, "alpha": 1.4, "metric": "l2", "reorder": "gorder",
               "sweeps_quick": [24, 48, 96, 160], "sweeps_full": [24, 32, 48, 64, 96, 128, 200]},
    },
    "glove-100-angular": {
        "hdf5": "glove-100-angular.hdf5",
        "metric": "angular (d^2/2 fixed GT)",
        "angular": True,
        "fix_glove100": True,
        "shape": "1.18M x 100D",
        "ngt": {"metric": "E", "ang": True, "dsub": 2, "anng_edge": 20, "anng_search_edge": 20, "anng_eps": 0.05},
        "scann": {"dist": "dot_product", "angular": True, "n_leaves": 2000, "avq": 0.2, "dpb": 2,
                  "sweeps": [(60, 110), (130, 150), (170, 200), (310, 300), (500, 500), (800, 1000)]},
        "af": {"mode": "scantier_res", "M": 64, "K": 2048, "alpha": 1.2, "metric": "angular", "reorder": "gorder",
               "sweeps_quick": [(50, 100), (108, 190), (220, 260), (405, 310), (500, 400)],
               "sweeps_full": [(40, 80), (50, 100), (80, 150), (108, 190), (220, 260), (405, 310), (500, 400)]},
    },
    "glove-25-angular": {
        "hdf5": "glove-25-angular.hdf5",
        "metric": "angular",
        "angular": True,
        "shape": "1.18M x 25D",
        "ngt": {"metric": "E", "ang": True, "dsub": 1, "anng_edge": 100, "anng_search_edge": 40, "anng_eps": 0.1},
        "scann": {"dist": "dot_product", "angular": True, "n_leaves": 2000, "avq": 0.2, "dpb": 1,
                  "sweeps": [(20, 60), (40, 100), (80, 160), (140, 250), (220, 400), (400, 700)]},
        "af": {"mode": "glove25_sq4u", "M": 48, "K": 256, "alpha": 1.4, "metric": "angular", "reorder": "bfs",
               "sweeps_quick": [(19, 18, 0.30), (28, 24, 0.30), (44, 36, 0.30), (68, 52, 0.32), (110, 80, -1.0)],
               "sweeps_full": [(19, 18, 0.30), (28, 24, 0.30), (44, 36, 0.30), (68, 52, 0.32), (110, 80, -1.0)]},
    },
    "gist-960-euclidean": {
        "hdf5": "gist-960-euclidean.hdf5",
        "metric": "euclidean",
        "angular": False,
        "shape": "1M x 960D",
        "ngt": {"metric": "2", "ang": False, "dsub": 2, "anng_edge": 20, "anng_search_edge": 20, "anng_eps": 0.05},
        "scann": {"dist": "squared_l2", "angular": False, "n_leaves": 2000, "avq": 0.2, "dpb": 4,
                  "sweeps": [(50, 360), (100, 800), (250, 2000), (400, 3000), (600, 5000)]},
        "af": {"mode": "sq4u", "M": 96, "K": 1024, "alpha": 1.5, "metric": "l2", "reorder": "gorder",
               "sweeps_quick": [64, 160, 320, 560], "sweeps_full": [64, 96, 160, 280, 420, 560]},
    },
}

NGT_SWEEPS = [
    (1.2, 0.92), (1.5, 0.96), (2.0, 0.99), (2.0, 1.01), (3.0, 1.03),
    (5.0, 1.06), (8.0, 1.09), (12.0, 1.12), (20.0, 1.15),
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

    avx512_req = {"avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx512vbmi", "avx512_vpopcntdq"}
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
                subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(tmp_path), url], check=True)
                os.replace(tmp_path, raw_path)
            else:
                for attempt in range(3):
                    try:
                        req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
                        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_path, "wb") as out_f:
                            shutil.copyfileobj(resp, out_f)
                        os.replace(tmp_path, raw_path)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(2 ** attempt)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(f"Failed downloading {url}: {exc}") from exc

    if cfg.get("fix_glove100"):
        fixed_path = work_dir / "glove-100-angular-annbfix.hdf5"
        if not fixed_path.exists():
            fixed_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_fixed = fixed_path.with_suffix(".tmp")
            shutil.copy2(raw_path, tmp_fixed)
            with h5py.File(tmp_fixed, "r+") as f:
                d = np.array(f["distances"][:], dtype=np.float32)
                f["distances"][:] = (d * d) * 0.5
            os.replace(tmp_fixed, fixed_path)
            print(f"[Data] Applied glove-100-angular GT fix (d^2/2) -> {fixed_path}", flush=True)
        return fixed_path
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
        k, np_, ef, ncs, psm, 0, -1.0, -1.0, threads, beam_mode,
        0.0, -1.0, -1.0, -1.0, 0, -1, scan_reorder, rpqm, avq, 0, teps, -1.0, 0, 0,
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
    p.init_index(max_elements=n_pts, ef_construction=400, M=hnsw_m, random_seed=42)
    p.set_num_threads(nthr)
    p.add_items(train, np.arange(n_pts, dtype=np.int64))
    p.save_index(str(hnsw_bin))

    grafted_dir = idx_dir.with_name(idx_dir.name + ".grafting")
    if grafted_dir.exists():
        shutil.rmtree(grafted_dir)
    subprocess.run([str(graft_bin), str(idx_dir), str(hnsw_bin), str(grafted_dir)], check=True)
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
    skip_vamana = mode in ("sq4u", "fp16_hs", "glove25_sq4u", "scantier_res")
    build_m = 0 if skip_vamana else af_cfg["M"]
    build_reorder = "none" if skip_vamana else af_cfg["reorder"]

    t_build0 = time.perf_counter()
    if not (idx_dir / "aqindex").exists():
        subprocess.run(
            [
                str(bidx), str(hdf5_path), str(idx_dir),
                str(build_m), str(af_cfg["K"]), str(af_cfg["alpha"]),
                af_cfg["metric"], build_reorder, "0", str(nthr), "50000",
            ],
            check=True,
        )

    if mode in ("sq4u", "fp16_hs", "glove25_sq4u"):
        hnsw_m = 24 if af_cfg["M"] == 48 else 32
        build_hnsw_graft_if_needed(graft, idx_dir, hdf5_path, af_cfg["metric"], nthr, hnsw_m=hnsw_m)
        if mode in ("sq4u", "glove25_sq4u") and not (idx_dir / "mt_sq4u.bin").exists():
            subprocess.run([str(cli), "sq4u-build", str(idx_dir)], check=True)
    elif mode == "scantier_res":
        marker = idx_dir / ".scantier_res_ready"
        if not marker.exists():
            subprocess.run(
                [
                    str(cli), "bench", str(idx_dir), str(hdf5_path),
                    "--retrain-k=2048", "--rpq-res=1", f"--save-dir={idx_dir}",
                ] + make_arcflare_pos(np_=50, ef=10, ncs=0, psm=0, threads=nthr, scan_reorder=100, rpqm=50, avq=0.2),
                check=True,
            )
            marker.write_text("ok\n", encoding="utf-8")

    build_s = time.perf_counter() - t_build0
    sweeps = af_cfg["sweeps_quick"] if profile == "quick" else af_cfg["sweeps_full"]
    rows: list[dict[str, Any]] = []

    for sw in sweeps:
        if mode == "sq4u":
            ef = int(sw)
            flags = ["--hnsw-seed=1", "--sq4u=1", "--pf2hop=1"]
            q1, rec = run_arcflare_cmd(cli, idx_dir, hdf5_path, flags, make_arcflare_pos(np_=1, ef=ef, threads=1, beam_mode="sq4"), single_core)
            qb, _ = run_arcflare_cmd(cli, idx_dir, hdf5_path, flags, make_arcflare_pos(np_=1, ef=ef, threads=nthr, beam_mode="sq4"), all_cores)
            label = f"sq4u_hs_pf2 ef={ef}"
        elif mode == "fp16_hs":
            ef = int(sw)
            flags = ["--hnsw-seed=1"]
            q1, rec = run_arcflare_cmd(cli, idx_dir, hdf5_path, flags, make_arcflare_pos(np_=1, ef=ef, ncs=64, psm=24, threads=1, beam_mode="fp16"), single_core)
            qb, _ = run_arcflare_cmd(cli, idx_dir, hdf5_path, flags, make_arcflare_pos(np_=1, ef=ef, ncs=64, psm=24, threads=nthr, beam_mode="fp16"), all_cores)
            label = f"fp16_hs ef={ef}"
        elif mode == "glove25_sq4u":
            ef, rn, teps = sw
            flags = ["--hnsw-seed=1", "--sq4u=1", f"--rerank-n={rn}"]
            extra_env = {"AF_IMPLICIT_RERANK": "0"}
            q1, rec = run_arcflare_cmd(cli, idx_dir, hdf5_path, flags, make_arcflare_pos(np_=1, ef=ef, threads=1, beam_mode="sq4", teps=teps), single_core, extra_env)
            qb, _ = run_arcflare_cmd(cli, idx_dir, hdf5_path, flags, make_arcflare_pos(np_=1, ef=ef, threads=nthr, beam_mode="sq4", teps=teps), all_cores, extra_env)
            label = f"sq4u_m48 ef={ef} rn={rn}"
        elif mode == "scantier_res":
            np_v, sr_v = sw
            q1, rec = run_arcflare_cmd(cli, idx_dir, hdf5_path, [], make_arcflare_pos(np_=np_v, ef=10, ncs=0, psm=0, threads=1, scan_reorder=sr_v), single_core)
            qb, _ = run_arcflare_cmd(cli, idx_dir, hdf5_path, [], make_arcflare_pos(np_=np_v, ef=10, ncs=0, psm=0, threads=nthr, scan_reorder=sr_v), all_cores)
            label = f"scantier_res np={np_v} sr={sr_v}"
        else:
            raise ValueError(f"Unknown ArcFlare mode: {mode}")

        rows.append({"cfg": label, "recall_annb": rec, "qps_solo_1t": q1, "qps_batch": qb})
        print(f"[ArcFlare] {ds_name} {label} rec={rec:.4f} 1t={q1:.1f} b{nthr}={qb:.1f}", flush=True)

    git_ver = "unknown"
    try:
        git_ver = subprocess.check_output(
            ["git", "-C", str(Path(__file__).resolve().parent.parent), "rev-parse", "--short", "HEAD"],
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


def _ngt_batch_worker(cid: int, core_id: int, n_procs: int, idx_path: str, max_edge: int, test_npy: str, k: int, sweeps: list[tuple[float, float]], start_bar: Any, end_bar: Any) -> None:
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
    build_env = {**os.environ, "OMP_NUM_THREADS": str(nthr), "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}

    t0 = time.perf_counter()
    if onng.exists() and not (onng / "obj").exists():
        shutil.rmtree(onng, ignore_errors=True)
    if not onng.exists():
        if not anng.exists():
            subprocess.check_call(
                [
                    ngt_bin, "create", "-it", f"-p{nthr}", "-b500", "-ga", "-of",
                    f"-D{ncfg['metric']}", f"-d{train.shape[1]}", f"-E{anng_e}", f"-S{anng_se}", f"-e{anng_eps}",
                    "-P0", "-B30", "-T4", str(anng),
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
                + prep_code +
                f"idx = ngtpy.Index(path={str(anng)!r}); "
                f"idx.batch_insert(train, num_threads={nthr}, debug=False); "
                "idx.save(); idx.close()"
            )
            subprocess.check_call([sys.executable, "-c", helper], env=build_env)
        subprocess.check_call(
            [ngt_bin, "reconstruct-graph", "-mS", "-E64", "-o64", "-i120", str(anng), str(onng)],
            env=build_env,
        )

    if not (onng / "qg").exists():
        subprocess.check_call([qbg_bin, "create-qg", "-Q", str(ncfg["dsub"]), str(onng)], env=build_env)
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
        print(f"[NGT-QG] {ds_name} [1t] re={rexp} eps={eps} rec={rec:.4f} 1t={qps_1t:.1f}", flush=True)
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
                args=(cid, cores[cid], batch_procs, str(onng), max_edge, str(test_npy), _K, active_sweeps, start_bar, end_bar),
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
            print(f"[NGT-QG] {ds_name} [b{batch_procs}] re={rexp} eps={eps} qps={qps_b:.1f}", flush=True)
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
    else:
        print(f"[NGT-QG] {ds_name} batch skipped (single-proc RSS={rss_mb:.0f} MiB, RAM={mem_gib:.1f} GiB)", flush=True)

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
        .tree(sc_cfg["n_leaves"], 1, training_sample_size=len(X), spherical=spherical, quantize_centroids=True)
        .score_ah(sc_cfg["dpb"], anisotropic_quantization_threshold=sc_cfg["avq"])
        .reorder(1)
        .build()
    )
    build_s = time.perf_counter() - t0
    print(f"[SCaNN] {ds_name} build_s={build_s:.2f}", flush=True)

    sweeps = sc_cfg["sweeps"][:4] if profile == "quick" else sc_cfg["sweeps"]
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
            searcher.search_batched_parallel(tq[:min(500, nq)], _K, reorder, leaves)
        t_b = time.perf_counter()
        searcher.search_batched_parallel(tq, _K, reorder, leaves)
        qps_b = nq / (time.perf_counter() - t_b)

        rows.append({"cfg": f"L={leaves} R={reorder}", "recall_annb": rec, "qps_solo_1t": qps_1t, "qps_batch": qps_b})
        print(f"[SCaNN] {ds_name} L={leaves} R={reorder} rec={rec:.4f} 1t={qps_1t:.1f} b{nthr}={qps_b:.1f}", flush=True)

    return {
        "version": getattr(scann, "__version__", "1.4.2"),
        "build_s": round(build_s, 2),
        "batch_threads": nthr,
        "rows": rows,
        "error": None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run ArcFlare vs NGT-QG vs SCaNN benchmark on one dataset.")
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
            if eng == "arcflare":
                result["engines"][eng] = benchmark_arcflare(args.dataset, cfg, hdf5_path, build_dir, work_dir, args.profile)
            elif eng == "ngt-qg":
                result["engines"][eng] = benchmark_ngtqg(args.dataset, cfg, hdf5_path, work_dir, args.profile)
            elif eng == "scann":
                result["engines"][eng] = benchmark_scann(args.dataset, cfg, hdf5_path, args.profile)
            else:
                raise ValueError(f"Unknown engine: {eng}")
        except Exception as exc:
            print(f"[ERROR] engine={eng} dataset={args.dataset}: {exc}", file=sys.stderr, flush=True)
            result["engines"][eng] = {"version": None, "build_s": None, "batch_threads": None, "rows": [], "error": str(exc)}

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
    if all(v.get("error") for v in result["engines"].values()):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
