#!/usr/bin/env python3
"""Merge per-dataset CI benchmark JSONs into unified JSON & Markdown comparison tables."""
import argparse
import json
import math
from pathlib import Path
from typing import Any

BANDS = [0.90, 0.95, 0.99]
MODES = [("qps_solo_1t", "Solo 1T"), ("qps_batch", "Batch (All Cores)")]
ENGINE_ORDER = ["arcflare", "ngt-qg", "scann"]
ENGINE_LABELS = {
    "arcflare": "ArcFlare",
    "ngt-qg": "NGT-QG (v2.8.3)",
    "scann": "SCaNN (1.4.2)",
}
DATASET_ORDER = [
    "fashion-mnist-784-euclidean",
    "lastfm-64-dot",
    "nytimes-256-angular",
    "sift-128-euclidean",
    "glove-100-angular",
    "glove-25-angular",
    "gist-960-euclidean",
]


def pareto_frontier(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return Pareto-optimal (recall, qps) frontier sorted ascending by recall."""
    valid = [(float(r), float(q)) for r, q in points if r is not None and q is not None and q > 0]
    if not valid:
        return []
    valid.sort(key=lambda x: (-x[0], -x[1]))
    front: list[tuple[float, float]] = []
    best_q = -1.0
    for r, q in valid:
        if q > best_q:
            front.append((r, q))
            best_q = q
    front.reverse()
    return front


def interp_qps(points: list[tuple[float, float]], target: float) -> float | None:
    """Log-linear QPS interpolation over Pareto frontier without extrapolation."""
    front = pareto_frontier(points)
    if not front:
        return None
    max_r = front[-1][0]
    min_r = front[0][0]
    if target > max_r + 1e-6:
        return None
    if target <= min_r:
        return front[0][1]
    for (r0, q0), (r1, q1) in zip(front[:-1], front[1:]):
        if r0 - 1e-9 <= target <= r1 + 1e-9:
            if abs(r1 - r0) < 1e-12:
                return max(q0, q1)
            t = (target - r0) / (r1 - r0)
            return math.exp(math.log(q0) * (1.0 - t) + math.log(q1) * t)
    return front[-1][1] if abs(max_r - target) <= 1e-4 else None


def fmt_qps(val: float | None, max_rec: float | None = None, err: str | None = None) -> str:
    if val is None:
        if err:
            return "ERR"
        if max_rec is not None:
            return f"N/R (max {max_rec:.3f})"
        return "-"
    if val >= 10000:
        return f"{val:,.0f}"
    if val >= 100:
        return f"{val:,.1f}"
    return f"{val:.2f}"


def fmt_ratio(af: float | None, comp: float | None) -> str:
    if af is None or comp is None or comp <= 0:
        return "-"
    return f"**{af / comp:.2f}x**"


def fmt_isa(sys_info: dict[str, Any]) -> str:
    if sys_info.get("has_avx512"):
        march = sys_info.get("target_march") or "icelake-server"
        return f"AVX-512 ({march})"
    if sys_info.get("has_avx2"):
        march = sys_info.get("target_march") or "haswell"
        return f"AVX2 ({march})"
    return "scalar"


def fmt_zmm(val: Any) -> str:
    return f"{val:,}" if isinstance(val, int) else "-"


def collect_results(results_dir: Path) -> list[dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for p in sorted(results_dir.rglob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(data, dict) and "dataset" in data and "engines" in data:
            loaded[data["dataset"]] = data
    ordered = [loaded[ds] for ds in DATASET_ORDER if ds in loaded]
    for ds in sorted(loaded):
        if ds not in DATASET_ORDER:
            ordered.append(loaded[ds])
    return ordered


def build_summary(datasets: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    sys_info = datasets[0].get("system", {}) if datasets else {}
    engine_versions: dict[str, str] = {}
    for ds_obj in datasets:
        for eng, payload in ds_obj.get("engines", {}).items():
            ver = payload.get("version")
            if ver and eng not in engine_versions:
                engine_versions[eng] = str(ver)

    lines: list[str] = [
        "<!-- arcflare-remote-bench -->",
        "## Remote ANN-Benchmarks Comparison: ArcFlare vs NGT-QG vs SCaNN",
        "",
    ]
    if sys_info:
        lines.extend([
            f"- **Metric:** Exact ANN-Benchmarks epsilon `recall_annb` @10 (`<= d_k + 1e-3`; `glove-100-angular` uses corrected `d^2 / 2` cosine ground truth)",
            f"- **Engines:** ArcFlare (`{engine_versions.get('arcflare', 'n/a')}`), NGT-QG (`{engine_versions.get('ngt-qg', 'n/a')}`), SCaNN (`{engine_versions.get('scann', 'n/a')}`)",
            "",
            "### Runner Hardware & AVX-512 Codegen Verification",
            "",
            "| Dataset | Runner CPU | ISA / Target | vCPUs / RAM | ArcFlare `zmm` | NGT `zmm` |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ])
        for ds_obj in datasets:
            ds_sys = ds_obj.get("system", {})
            ds_eng = ds_obj.get("engines", {})
            af_zmm = ds_eng.get("arcflare", {}).get("zmm_count")
            nq_zmm = ds_eng.get("ngt-qg", {}).get("zmm_count")
            lines.append(
                f"| `{ds_obj['dataset']}` | `{ds_sys.get('cpu_model', 'unknown')}` | "
                f"`{fmt_isa(ds_sys)}` | {ds_sys.get('cpus', '?')}C / {ds_sys.get('mem_gib', 0):.1f} GiB | "
                f"{fmt_zmm(af_zmm)} | {fmt_zmm(nq_zmm)} |"
            )
        lines.append("")

    summary_json: dict[str, Any] = {
        "system": sys_info,
        "engine_versions": engine_versions,
        "datasets": {},
    }

    lines.extend([
        "### Summary Speedup Overview (Interpolated QPS on Pareto Frontier)",
        "",
        "| Dataset | Metric | Mode | Band | ArcFlare QPS | NGT-QG QPS | SCaNN QPS | AF / NGT-QG | AF / SCaNN |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    detail_sections: list[str] = []

    for ds_obj in datasets:
        ds_name = ds_obj["dataset"]
        metric = ds_obj.get("metric", "")
        shape = ds_obj.get("shape", "")
        eng_map = ds_obj.get("engines", {})
        ds_sys = ds_obj.get("system", {})

        ds_summary: dict[str, Any] = {"metric": metric, "shape": shape, "system": ds_sys, "modes": {}}
        detail_sections.append(
            f"### {ds_name} (`{metric}`, `{shape}`, `{ds_sys.get('cpu_model', 'unknown')}`, `{fmt_isa(ds_sys)}`)"
        )
        detail_sections.append("")

        for mode_key, mode_label in MODES:
            mode_summary: dict[str, Any] = {}
            band_vals: dict[str, dict[float, float | None]] = {}
            max_recs: dict[str, float | None] = {}

            detail_sections.append(f"#### {mode_label}")
            detail_sections.append("")
            detail_sections.append("| Engine | Build (s) | Threads | Max Recall | @0.90 QPS | @0.95 QPS | @0.99 QPS |")
            detail_sections.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

            for eng in ENGINE_ORDER:
                if eng not in eng_map:
                    continue
                payload = eng_map[eng]
                rows = payload.get("rows", [])
                err = payload.get("error")
                pts = [
                    (r.get("recall_annb"), r.get(mode_key))
                    for r in rows
                    if r.get("recall_annb") is not None and r.get(mode_key) is not None
                ]
                max_r = max((r for r, _ in pts), default=None)
                max_recs[eng] = max_r
                vals = {b: interp_qps(pts, b) for b in BANDS}
                band_vals[eng] = vals
                thr = 1 if mode_key == "qps_solo_1t" else payload.get("batch_threads", "-")
                build_s = payload.get("build_s")
                build_str = f"{build_s:.1f}" if isinstance(build_s, (int, float)) else "-"
                max_r_str = f"{max_r:.4f}" if max_r is not None else ("ERR" if err else "-")

                detail_sections.append(
                    f"| {ENGINE_LABELS.get(eng, eng)} | {build_str} | {thr} | {max_r_str} | "
                    f"{fmt_qps(vals[0.90], max_r, err)} | {fmt_qps(vals[0.95], max_r, err)} | {fmt_qps(vals[0.99], max_r, err)} |"
                )
                if err:
                    detail_sections.append(f"| _{ENGINE_LABELS.get(eng, eng)} note_ | colspan | - | - | `{err[:80]}` | - | - |")

                mode_summary[eng] = {
                    "build_s": build_s,
                    "threads": thr,
                    "max_recall": max_r,
                    "qps_at_recall": {str(b): vals[b] for b in BANDS},
                    "error": err,
                }

            af_vals = band_vals.get("arcflare", {})
            nq_vals = band_vals.get("ngt-qg", {})
            sc_vals = band_vals.get("scann", {})

            for b in BANDS:
                af_q = af_vals.get(b)
                nq_q = nq_vals.get(b)
                sc_q = sc_vals.get(b)
                lines.append(
                    f"| `{ds_name}` | `{metric}` | {mode_label} | {b:.2f} | "
                    f"{fmt_qps(af_q, max_recs.get('arcflare'))} | "
                    f"{fmt_qps(nq_q, max_recs.get('ngt-qg'))} | "
                    f"{fmt_qps(sc_q, max_recs.get('scann'))} | "
                    f"{fmt_ratio(af_q, nq_q)} | {fmt_ratio(af_q, sc_q)} |"
                )

            ds_summary["modes"][mode_key] = mode_summary
            detail_sections.append("")

        detail_sections.append("<details>")
        detail_sections.append(f"<summary>Raw sweep points for {ds_name}</summary>")
        detail_sections.append("")
        detail_sections.append("| Engine | Params | Recall@10 | Solo 1T QPS | Batch QPS |")
        detail_sections.append("| --- | --- | ---: | ---: | ---: |")
        for eng in ENGINE_ORDER:
            if eng not in eng_map:
                continue
            for r in eng_map[eng].get("rows", []):
                detail_sections.append(
                    f"| {ENGINE_LABELS.get(eng, eng)} | `{r.get('cfg', '')}` | "
                    f"{r.get('recall_annb', 0.0):.4f} | "
                    f"{fmt_qps(r.get('qps_solo_1t'))} | "
                    f"{fmt_qps(r.get('qps_batch'))} |"
                )
        detail_sections.append("")
        detail_sections.append("</details>")
        detail_sections.append("")

        summary_json["datasets"][ds_name] = ds_summary

    if not datasets:
        lines.append("| _none_ | - | - | - | - | - | - | - | - |")

    lines.append("")
    lines.extend(detail_sections)
    return summary_json, "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge per-dataset CI benchmark JSON files.")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    datasets = collect_results(Path(args.results_dir))
    summary_json, md_text = build_summary(datasets)

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    Path(args.out_md).write_text(md_text, encoding="utf-8")
    print(f"Merged {len(datasets)} dataset(s) -> {args.out_md} / {args.out_json}")


if __name__ == "__main__":
    main()
