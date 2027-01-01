#!/usr/bin/env python3
"""Self-contained 5-minute reproduction benchmark for ArcFlare and installed baselines.

Evaluates single-thread (1T core-pinned) and multi-thread batch QPS, official
ANN-Benchmarks Recall@k (epsilon = 1e-3; currently supports `euclidean` and `angular` datasets),
build time, peak RSS, and CV% across runs.
"""

import argparse
import os
import resource
import statistics
import time
import urllib.request

ALL_CPUS = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None


def download_dataset(name: str, data_dir: str) -> str:
    os.makedirs(data_dir, exist_ok=True)
    path = os.path.join(data_dir, f"{name}.hdf5")
    if not os.path.exists(path):
        url = f"https://ann-benchmarks.com/{name}.hdf5"
        print(f"Downloading {url} -> {path} ...", flush=True)
        urllib.request.urlretrieve(url, path)
    return path


def eval_recall_annb(
    X_train,
    X_test,
    gt_dists,
    res_list,
    metric: str,
    k: int,
) -> float:
    import numpy as np

    hits = 0
    q_norms = np.linalg.norm(X_test, axis=1) if metric == "angular" else None
    for i in range(len(X_test)):
        ids = []
        seen = set()
        for idx in res_list[i]:
            ii = int(idx)
            if ii >= 0 and ii not in seen:
                seen.add(ii)
                ids.append(ii)
        if not ids:
            continue
        thr = float(gt_dists[i, k - 1]) + 1e-3
        if metric == "euclidean":
            dists = np.linalg.norm(X_train[ids] - X_test[i], axis=1)
        elif metric == "angular":
            c = X_train[ids]
            dists = 1.0 - (c @ X_test[i]) / (np.linalg.norm(c, axis=1) * q_norms[i])
        else:
            raise ValueError(f"Unsupported metric {metric}")
        hits += int(np.sum(dists <= thr))
    return hits / (len(X_test) * k)


def time_queries(run_1t_fn, run_batch_fn, X_test, runs: int, core: int):
    # Warmup
    run_1t_fn(X_test[: min(100, len(X_test))])
    if ALL_CPUS is not None:
        os.sched_setaffinity(0, {core})
    qps_1t, best_t1, res1 = [], float("inf"), None
    for _ in range(runs):
        t0 = time.perf_counter()
        cur = run_1t_fn(X_test)
        dt = time.perf_counter() - t0
        qps_1t.append(len(X_test) / dt)
        if dt < best_t1:
            best_t1, res1 = dt, cur
    if ALL_CPUS is not None:
        os.sched_setaffinity(0, ALL_CPUS)

    run_batch_fn(X_test[: min(256, len(X_test))])
    qps_b, best_tb, resb = [], float("inf"), None
    for _ in range(runs):
        t0 = time.perf_counter()
        cur = run_batch_fn(X_test)
        dt = time.perf_counter() - t0
        qps_b.append(len(X_test) / dt)
        if dt < best_tb:
            best_tb, resb = dt, cur

    def _stats(vals):
        m = statistics.mean(vals)
        cv = (statistics.pstdev(vals) / m * 100.0) if m > 0 else 0.0
        return max(vals), cv

    b1, cv1 = _stats(qps_1t)
    bb, cvb = _stats(qps_b)
    return b1, cv1, res1, bb, cvb, resb


def bench_arcflare(X_train, X_test, gt_dists, metric, k, runs, core):
    import arcflare
    import numpy as np

    af_metric = "cosine" if metric == "angular" else "l2"
    idx = arcflare.Index(
        dimension=X_train.shape[1],
        metric=af_metric,
        m=24,
        ef_construction=200,
        quantization="auto",
    )
    t0 = time.perf_counter()
    idx.build(X_train)
    bt = time.perf_counter() - t0
    rows = []
    for ef, rn in [(32, 32), (64, 48), (120, 64), (200, 80)]:
        idx.set_search_config(
            arcflare.SearchConfig(k=k, ef=ef, advanced=arcflare.AdvancedSearchConfig(rerank_n=rn))
        )
        out1 = np.empty(k, dtype=np.int64)

        def run1(queries):
            res = []
            for q in queries:
                idx.prepare_query(q, out1)
                idx.run_prepared_query()
                res.append(out1.copy())
            return res

        def runb(queries):
            return idx.search_batch(queries)

        q1, cv1, r1, qb, cvb, rb = time_queries(run1, runb, X_test, runs, core)
        rec = eval_recall_annb(X_train, X_test, gt_dists, r1, metric, k)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rows.append((f"ArcFlare(ef={ef})", rec, q1, cv1, qb, cvb, bt, rss_mb))
    return rows


def bench_hnswlib(X_train, X_test, gt_dists, metric, k, runs, core):
    import hnswlib
    import numpy as np

    space = "cosine" if metric == "angular" else "l2"
    p = hnswlib.Index(space=space, dim=X_train.shape[1])
    t0 = time.perf_counter()
    p.init_index(max_elements=len(X_train), ef_construction=200, M=24)
    p.add_items(X_train, np.arange(len(X_train)))
    bt = time.perf_counter() - t0
    rows = []
    for ef in [40, 80, 150, 300]:
        p.set_ef(ef)

        def run1(queries):
            p.set_num_threads(1)
            return [p.knn_query(q, k=k)[0][0] for q in queries]

        def runb(queries):
            p.set_num_threads(os.cpu_count() or 1)
            return p.knn_query(queries, k=k)[0]

        q1, cv1, r1, qb, cvb, _ = time_queries(run1, runb, X_test, runs, core)
        rec = eval_recall_annb(X_train, X_test, gt_dists, r1, metric, k)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rows.append((f"HNSWlib(ef={ef})", rec, q1, cv1, qb, cvb, bt, rss_mb))
    return rows


def bench_faiss(X_train, X_test, gt_dists, metric, k, runs, core):
    import faiss
    import numpy as np

    X_tr = X_train.astype(np.float32, copy=True)
    X_te = X_test.astype(np.float32, copy=True)
    if metric == "angular":
        faiss.normalize_L2(X_tr)
        faiss.normalize_L2(X_te)
    idx = faiss.IndexHNSWFlat(X_tr.shape[1], 24)
    idx.hnsw.efConstruction = 200
    t0 = time.perf_counter()
    idx.add(X_tr)
    bt = time.perf_counter() - t0
    rows = []
    for ef in [40, 80, 150, 300]:
        idx.hnsw.efSearch = ef

        def run1(queries):
            faiss.omp_set_num_threads(1)
            return [idx.search(q[None, :], k)[1][0] for q in queries]

        def runb(queries):
            faiss.omp_set_num_threads(os.cpu_count() or 1)
            return idx.search(queries, k)[1]

        q1, cv1, r1, qb, cvb, _ = time_queries(run1, runb, X_te, runs, core)
        rec = eval_recall_annb(X_train, X_test, gt_dists, r1, metric, k)
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        rows.append((f"FAISS-HNSW(ef={ef})", rec, q1, cv1, qb, cvb, bt, rss_mb))
    return rows


RUNNERS = {
    "arcflare": bench_arcflare,
    "hnswlib": bench_hnswlib,
    "faiss": bench_faiss,
}


def main():
    ap = argparse.ArgumentParser(description="ArcFlare 5-minute reproduction benchmark")
    ap.add_argument(
        "--dataset",
        default="fashion-mnist-784-euclidean",
        help="ANN-Benchmarks dataset name (euclidean or angular)",
    )
    ap.add_argument("--data-dir", default="data")
    ap.add_argument(
        "--engines", default="auto", help="Comma-separated: arcflare,hnswlib,faiss (or auto)"
    )
    ap.add_argument("--core", type=int, default=2, help="Physical core ID for 1T pinning")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()

    import h5py
    import numpy as np

    ds_path = download_dataset(args.dataset, args.data_dir)
    with h5py.File(ds_path, "r") as f:
        X_train = np.array(f["train"], dtype=np.float32)
        X_test = np.array(f["test"], dtype=np.float32)
        gt_dists = np.array(f["distances"])
        metric = str(f.attrs["distance"])

    if args.engines == "auto":
        engines = []
        for name in ("arcflare", "hnswlib", "faiss"):
            try:
                __import__(name)
                engines.append(name)
            except ImportError:
                pass
    else:
        engines = [e.strip() for e in args.engines.split(",") if e.strip()]

    if not engines:
        raise SystemExit(
            "No benchmarkable engines installed (install arcflare, hnswlib, or faiss-cpu)."
        )

    print(
        f"\nDataset: {args.dataset} (train={X_train.shape}, test={X_test.shape}, metric={metric}, k={args.k})"
    )
    print("| Engine | Recall@k | 1T QPS (CV%) | Batch QPS (CV%) | Build (s) | RSS (MiB) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for eng in engines:
        for name, rec, q1, cv1, qb, cvb, bt, rss in RUNNERS[eng](
            X_train, X_test, gt_dists, metric, args.k, args.runs, args.core
        ):
            print(
                f"| {name} | {rec:.4f} | {q1:,.0f} ({cv1:.1f}%) | {qb:,.0f} ({cvb:.1f}%) | {bt:.2f} | {rss:,.0f} |"
            )


if __name__ == "__main__":
    main()
