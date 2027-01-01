#!/usr/bin/env python3
"""Merge multi-dataset / 2D-matrix CI benchmark JSON results into a unified Markdown summary."""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

DATASET_ORDER = [
    "fashion-mnist-784-euclidean",
    "mnist-784-euclidean",
    "lastfm-64-dot",
    "nytimes-256-angular",
    "sift-128-euclidean",
    "glove-100-angular",
    "glove-25-angular",
    "gist-960-euclidean",
    "kosarak-jaccard",
]

ENGINE_ORDER = [
    "arcflare",
    "glass",
    "ngt-qg",
    "scann",
    "usearch",
    "faiss-hnsw",
    "hnswlib",
    "nmslib",
]

ENGINE_LABELS = {
    "arcflare": "ArcFlare",
    "glass": "Glass",
    "ngt-qg": "NGT-QG",
    "scann": "SCaNN",
    "usearch": "USearch",
    "faiss-hnsw": "FAISS-HNSW",
    "hnswlib": "HNSWlib",
    "nmslib": "NMSLIB",
}

TARGETS = [0.99, 0.95, 0.90]


def pick_best_at_recall(rows: list[dict[str, Any]], target: float) -> dict[str, Any] | None:
    """Return the fastest qualifying row (highest Solo 1T QPS) at recall_annb >= target."""
    qualifying = [r for r in rows if float(r.get("recall_annb", 0.0)) >= target]
    if not qualifying:
        return None
    return max(
        qualifying,
        key=lambda r: (float(r.get("qps_solo_1t", 0.0)), float(r.get("recall_annb", 0.0))),
    )


def fmt_qps(val: float | None) -> str:
    if val is None or val <= 0:
        return "-"
    return f"{val:,.0f}" if val >= 100 else f"{val:,.1f}"


def fmt_ratio(af: float | None, other: float | None) -> str:
    if af is None or other is None or af <= 0 or other <= 0:
        return "-"
    r = af / other
    return f"**{r:.2f}x**" if r >= 1.0 else f"{r:.2f}x"


def _dataset_sort_key(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
    ds_name = item[0]
    try:
        return (DATASET_ORDER.index(ds_name), ds_name)
    except ValueError:
        return (len(DATASET_ORDER), ds_name)


def merge_results(raw_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge per-(dataset, engine) or per-dataset JSON payloads into one record per dataset."""
    by_ds: dict[str, dict[str, Any]] = {}
    for rec in raw_results:
        ds_name = rec.get("dataset", "unknown")
        if ds_name not in by_ds:
            by_ds[ds_name] = {
                "dataset": ds_name,
                "metric": rec.get("metric", ""),
                "shape": rec.get("shape", ""),
                "profile": rec.get("profile", ""),
                "system": rec.get("system", {}),
                "engine_systems": {},
                "engines": {},
            }
        dst = by_ds[ds_name]
        if rec.get("system") and rec.get("engines"):
            for eng_name in rec["engines"]:
                dst["engine_systems"][eng_name] = rec["system"]
        for eng_name, eng_data in (rec.get("engines") or {}).items():
            dst["engines"][eng_name] = eng_data
        # Prefer ArcFlare's runner system as top-level default when present
        if "arcflare" in (rec.get("engines") or {}) and rec.get("system"):
            dst["system"] = rec["system"]

    return [v for _, v in sorted(by_ds.items(), key=_dataset_sort_key)]


def _active_engines(results: list[dict[str, Any]]) -> list[str]:
    present = {
        eng
        for r in results
        for eng in (r.get("engines") or {})
        if not (r["engines"][eng] or {}).get("skipped")
    }
    ordered = [e for e in ENGINE_ORDER if e in present]
    for e in sorted(present):
        if e not in ordered:
            ordered.append(e)
    return ordered


def _competitor_engines(active: list[str]) -> list[str]:
    return [e for e in active if e != "arcflare"]


def _format_engine_cell(eng_data: dict[str, Any] | None, target: float, field: str) -> str:
    if not eng_data or eng_data.get("skipped"):
        return "-"
    if eng_data.get("error"):
        return "ERR"
    best = pick_best_at_recall(eng_data.get("rows", []), target)
    if not best:
        return "<thr"
    return fmt_qps(best.get(field))


def build_summary(raw_results: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    results = merge_results(raw_results)
    active = _active_engines(results)
    competitors = _competitor_engines(active)

    lines: list[str] = [
        "# ArcFlare Multi-Algorithm AVX-512 ANN-Benchmarks Report",
        "",
        "Metric basis: `recall_annb` (`<= d_k + 1e-3`, ANN-Benchmarks epsilon definition), "
        "Solo 1T (pinned to 1 core), Batch (all runner vCPUs).",
        "",
        "## Hardware & AVX-512 Verification",
        "",
        "| Engine | CPUs Observed | AVX-512 Verified | Target `-march` | `zmm` Instr | Mean Build (s) |",
        "|---|---|---|---|---|---|",
    ]

    non_avx512_alerts: list[str] = []
    per_cell_hw_rows: list[str] = []

    for eng in active:
        cpus: list[str] = []
        marches: list[str] = []
        zmms: list[int] = []
        builds: list[float] = []
        avx_ok = 0
        avx_tot = 0
        for ds_res in results:
            eng_data = (ds_res.get("engines") or {}).get(eng)
            if not eng_data or eng_data.get("skipped"):
                continue
            sys_info = (ds_res.get("engine_systems") or {}).get(eng) or ds_res.get("system") or {}
            cpu = sys_info.get("cpu_model", "unknown")
            if cpu not in cpus:
                cpus.append(cpu)
            march = sys_info.get("target_march", "unknown")
            if march not in marches:
                marches.append(march)
            has_512 = bool(sys_info.get("has_avx512", False))
            avx_tot += 1
            if has_512:
                avx_ok += 1
            else:
                non_avx512_alerts.append(
                    f"`{ds_res['dataset']}` / `{ENGINE_LABELS.get(eng, eng)}` ran on `{cpu}` (non-AVX-512)"
                )
            if isinstance(eng_data.get("zmm_count"), int):
                zmms.append(eng_data["zmm_count"])
            if isinstance(eng_data.get("build_s"), (int, float)):
                builds.append(float(eng_data["build_s"]))
            zmm_cell = (
                f"{eng_data['zmm_count']:,}"
                if isinstance(eng_data.get("zmm_count"), int)
                else "wheel"
            )
            per_cell_hw_rows.append(
                f"| `{ds_res['dataset']}` | {ENGINE_LABELS.get(eng, eng)} | `{cpu}` ({sys_info.get('cpus', '?')} vCPU) "
                f"| {'yes' if has_512 else '**no**'} | `{march}` | {zmm_cell} | {eng_data.get('build_s', '-')} |"
            )

        cpu_str = ", ".join(f"`{c}`" for c in cpus[:2]) + (
            f" (+{len(cpus) - 2})" if len(cpus) > 2 else ""
        )
        avx_str = f"{avx_ok}/{avx_tot}" if avx_tot else "-"
        march_str = ", ".join(f"`{m}`" for m in marches) if marches else "-"
        zmm_str = f"{max(zmms):,}" if zmms else "wheel"
        build_str = f"{sum(builds) / len(builds):.1f}s" if builds else "-"
        lines.append(
            f"| **{ENGINE_LABELS.get(eng, eng)}** | {cpu_str or '-'} | {avx_str} | {march_str} | {zmm_str} | {build_str} |"
        )

    lines.append("")
    if non_avx512_alerts:
        lines.append("> [!WARNING]")
        lines.append("> Non-AVX-512 runner cells detected: " + "; ".join(non_avx512_alerts[:6]))
        lines.append("")

    if per_cell_hw_rows:
        lines.extend(
            [
                "<details>",
                "<summary>Per-(Dataset, Engine) Runner & Telemetry Details</summary>",
                "",
                "| Dataset | Engine | Runner CPU | AVX-512 | Target `-march` | `zmm` Instr | Build (s) |",
                "|---|---|---|---|---|---|---|",
                *per_cell_hw_rows,
                "",
                "</details>",
                "",
            ]
        )

    leaderboard: dict[str, list[dict[str, Any]]] = {}

    for target in TARGETS:
        t_key = f"{target:.2f}"
        leaderboard[t_key] = []
        lines.extend([f"## Leaderboard Overview (Recall >= {target:.2f})", ""])

        comp_headers = " | ".join(ENGINE_LABELS.get(e, e) for e in competitors)
        sep_cols = " | ".join("---:" for _ in competitors)
        lines.append(
            f"| Dataset | Metric | Mode | ArcFlare | Best Comp | AF / Best | {comp_headers} |"
        )
        lines.append(f"|---|---|---|---:|---|---:|{sep_cols}|")

        for r in results:
            ds_name = r["dataset"]
            metric = r.get("metric", "")
            engines = r.get("engines", {})

            af_best = None
            if (
                "arcflare" in engines
                and not engines["arcflare"].get("error")
                and not engines["arcflare"].get("skipped")
            ):
                af_best = pick_best_at_recall(engines["arcflare"].get("rows", []), target)

            comp_bests: dict[str, dict[str, Any] | None] = {}
            for eng in competitors:
                ed = engines.get(eng)
                if ed and not ed.get("error") and not ed.get("skipped"):
                    comp_bests[eng] = pick_best_at_recall(ed.get("rows", []), target)
                else:
                    comp_bests[eng] = None

            entry_modes: dict[str, Any] = {}
            for mode_label, field in [("Solo 1T", "qps_solo_1t"), ("Batch", "qps_batch")]:
                af_q = af_best.get(field) if af_best else None

                best_comp_eng = None
                best_comp_q: float | None = None
                for eng in competitors:
                    cb = comp_bests.get(eng)
                    q = cb.get(field) if cb else None
                    if q is not None and q > 0 and (best_comp_q is None or q > best_comp_q):
                        best_comp_q = q
                        best_comp_eng = eng

                best_comp_cell = (
                    f"{ENGINE_LABELS.get(best_comp_eng, best_comp_eng)}: {fmt_qps(best_comp_q)}"
                    if best_comp_eng
                    else "-"
                )
                ratio_cell = fmt_ratio(af_q, best_comp_q)
                comp_cells = " | ".join(
                    _format_engine_cell(engines.get(eng), target, field) for eng in competitors
                )
                ds_col = f"`{ds_name}`" if mode_label == "Solo 1T" else ""
                m_col = metric if mode_label == "Solo 1T" else ""
                lines.append(
                    f"| {ds_col} | {m_col} | {mode_label} | {fmt_qps(af_q)} | {best_comp_cell} | {ratio_cell} | {comp_cells} |"
                )

                entry_modes[mode_label] = {
                    "arcflare_qps": af_q,
                    "best_competitor": best_comp_eng,
                    "best_competitor_qps": best_comp_q,
                    "af_vs_best": (af_q / best_comp_q)
                    if (af_q and best_comp_q and best_comp_q > 0)
                    else None,
                    "engines": {
                        eng: (comp_bests[eng].get(field) if comp_bests.get(eng) else None)
                        for eng in active
                        if eng == "arcflare" or eng in comp_bests
                    },
                }

            leaderboard[t_key].append({"dataset": ds_name, "metric": metric, "modes": entry_modes})
        lines.append("")

    lines.append("## Per-Dataset Details")
    lines.append("")
    for r in results:
        ds_name = r["dataset"]
        shape = r.get("shape", "")
        metric = r.get("metric", "")
        lines.extend(
            [
                f"### `{ds_name}` ({shape}, {metric})",
                "",
                "| Engine | Version | Recall >= 0.99 (Solo 1T / Batch) | Recall >= 0.95 (Solo 1T / Batch) | Recall >= 0.90 (Solo 1T / Batch) | Build (s) | Status |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for eng in active:
            ed = (r.get("engines") or {}).get(eng)
            if not ed or ed.get("skipped"):
                continue
            label = ENGINE_LABELS.get(eng, eng)
            ver = ed.get("version") or "-"
            build_s = f"{ed['build_s']:.2f}" if isinstance(ed.get("build_s"), (int, float)) else "-"
            status = f"ERR: {str(ed['error'])[:80]}" if ed.get("error") else "OK"
            b_thr = ed.get("batch_threads") or "?"
            cells: list[str] = []
            for target in TARGETS:
                best = None if ed.get("error") else pick_best_at_recall(ed.get("rows", []), target)
                if best:
                    cells.append(
                        f"{fmt_qps(best.get('qps_solo_1t'))} / {fmt_qps(best.get('qps_batch'))} (`{best['cfg']}`, {b_thr}T)"
                    )
                else:
                    cells.append("below threshold" if not ed.get("error") else "error")
            lines.append(
                f"| **{label}** | `{ver}` | {cells[0]} | {cells[1]} | {cells[2]} | {build_s} | {status} |"
            )

        lines.append("")
        lines.append("<details>")
        lines.append(f"<summary>Raw sweep points for `{ds_name}`</summary>")
        lines.append("")
        lines.append("| Engine | Config | `recall_annb` | Solo 1T QPS | Batch QPS |")
        lines.append("|---|---|---:|---:|---:|")
        for eng in active:
            ed = (r.get("engines") or {}).get(eng)
            if not ed or ed.get("error") or ed.get("skipped"):
                continue
            label = ENGINE_LABELS.get(eng, eng)
            for row in ed.get("rows", []):
                lines.append(
                    f"| {label} | `{row['cfg']}` | {row['recall_annb']:.4f} | {fmt_qps(row.get('qps_solo_1t'))} | {fmt_qps(row.get('qps_batch'))} |"
                )
        lines.extend(["", "</details>", ""])

    payload = {"datasets": results, "active_engines": active, "leaderboard": leaderboard}
    return payload, "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Merge CI benchmark JSON files into Markdown and JSON reports."
    )
    ap.add_argument("--inputs", nargs="+", required=True, help="JSON files or glob patterns")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    paths: list[Path] = []
    for pat in args.inputs:
        matched = sorted(glob.glob(pat, recursive=True))
        if matched:
            paths.extend(Path(m) for m in matched)
        elif Path(pat).exists():
            paths.append(Path(pat))

    if not paths:
        raise SystemExit(f"No input JSON files matched: {args.inputs}")

    raw_results = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    payload, md_text = build_summary(raw_results)

    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(md_text, encoding="utf-8")
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Merged {len(paths)} JSON files across {len(payload['datasets'])} datasets -> {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
