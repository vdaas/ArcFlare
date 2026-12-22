#!/usr/bin/env python3
"""Validate raw Zen 5 AVX-512 benchmark JSONs and generate per-dataset Pareto SVGs and JSON summaries."""

import argparse
import glob
import json
import math
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from html import escape

ANNB_ALGOS = ["arcflare", "glass", "descartes", "scann", "faiss_hnsw", "hnswlib"]
VIBE_ALGOS = ["arcflare", "roargraph", "glass", "svs", "scann", "faiss"]

STYLE = {
    "arcflare": {
        "label": "ArcFlare",
        "color": "#e11d48",
        "width": 2.8,
        "marker": "circle",
        "r": 3.8,
    },
    "glass": {"label": "Glass", "color": "#2563eb", "width": 2.0, "marker": "square", "r": 3.2},
    "descartes": {
        "label": "Descartes",
        "color": "#7c3aed",
        "width": 2.0,
        "marker": "pentagon",
        "r": 3.4,
    },
    "roargraph": {
        "label": "RoarGraph",
        "color": "#7c3aed",
        "width": 2.0,
        "marker": "pentagon",
        "r": 3.4,
    },
    "scann": {"label": "ScaNN", "color": "#059669", "width": 2.0, "marker": "triangle", "r": 3.6},
    "svs": {"label": "SVS", "color": "#0891b2", "width": 2.0, "marker": "hexagon", "r": 3.3},
    "faiss_hnsw": {
        "label": "FAISS-HNSW",
        "color": "#ea580c",
        "width": 2.0,
        "marker": "cross",
        "r": 3.4,
    },
    "faiss": {"label": "FAISS", "color": "#ea580c", "width": 2.0, "marker": "cross", "r": 3.4},
    "hnswlib": {
        "label": "HNSWlib",
        "color": "#d97706",
        "width": 2.0,
        "marker": "diamond",
        "r": 3.5,
    },
}

CANDIDATE_YTICKS = [
    100,
    200,
    500,
    1000,
    2000,
    5000,
    10000,
    20000,
    50000,
    100000,
    200000,
    500000,
    1000000,
    2000000,
    5000000,
]


def fmt_qps(v: float) -> str:
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}".rstrip("0").rstrip(".") + "M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}".rstrip("0").rstrip(".") + "k"
    return str(int(round(v)))


def draw_marker(marker: str, x: float, y: float, r: float, color: str) -> str:
    if marker == "circle":
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{color}" stroke="#ffffff" stroke-width="0.9"/>'
    if marker == "square":
        s = r * 1.75
        return f'<rect x="{x - s / 2:.2f}" y="{y - s / 2:.2f}" width="{s:.2f}" height="{s:.2f}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>'
    if marker == "triangle":
        h = r * 1.15
        pts = f"{x:.2f},{y - h * 1.15:.2f} {x - h:.2f},{y + h * 0.85:.2f} {x + h:.2f},{y + h * 0.85:.2f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>'
    if marker == "diamond":
        d = r * 1.2
        pts = f"{x:.2f},{y - d:.2f} {x + d:.2f},{y:.2f} {x:.2f},{y + d:.2f} {x - d:.2f},{y:.2f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>'
    if marker == "pentagon":
        pts = " ".join(
            f"{x + r * 1.15 * math.cos(math.radians(-90 + 72 * i)):.2f},{y + r * 1.15 * math.sin(math.radians(-90 + 72 * i)):.2f}"
            for i in range(5)
        )
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>'
    if marker == "hexagon":
        pts = " ".join(
            f"{x + r * 1.15 * math.cos(math.radians(60 * i)):.2f},{y + r * 1.15 * math.sin(math.radians(60 * i)):.2f}"
            for i in range(6)
        )
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>'
    # cross / plus
    s = r * 1.1
    return (
        f'<path d="M{x - s:.2f},{y - s:.2f} L{x + s:.2f},{y + s:.2f} M{x - s:.2f},{y + s:.2f} L{x + s:.2f},{y - s:.2f}" '
        f'stroke="{color}" stroke-width="2.1" stroke-linecap="round"/>'
    )


def compute_pareto(pts: list) -> list:
    clean = [
        p
        for p in pts
        if isinstance(p.get("recall"), (int, float))
        and isinstance(p.get("qps"), (int, float))
        and math.isfinite(p["recall"])
        and math.isfinite(p["qps"])
        and 0.0 < p["recall"] <= 1.0001
        and p["qps"] > 0.0
    ]
    # Sort descending by recall, then descending by qps to keep non-dominated frontier
    clean.sort(key=lambda p: (-p["recall"], -p["qps"]))
    frontier = []
    max_qps = -1.0
    for p in clean:
        if p["qps"] > max_qps:
            frontier.append(p)
            max_qps = p["qps"]
    frontier.sort(key=lambda p: p["recall"])
    return frontier


def best_qps_at(pts: list, thr: float) -> float:
    c = [p["qps"] for p in pts if p.get("recall", 0.0) >= thr and p.get("qps", 0.0) > 0.0]
    return max(c) if c else 0.0


def render_panel(
    out: list,
    panel_id: str,
    title: str,
    xlabel: str,
    algos: list,
    algo_pts: dict,
    px: float,
    py: float,
    pw: float,
    ph: float,
    xmin: float = 0.80,
    xmax: float = 1.00,
):
    vis_qps = []
    for a in algos:
        for p in algo_pts.get(a, []):
            if p["recall"] >= xmin - 0.03 and p["qps"] > 0:
                vis_qps.append(p["qps"])
    if not vis_qps:
        vis_qps = [1000.0, 100000.0]
    log_min = math.floor(math.log10(min(vis_qps)) * 4.0) / 4.0 - 0.12
    log_max = math.ceil(math.log10(max(vis_qps)) * 4.0) / 4.0 + 0.15

    def sx(r: float) -> float:
        return px + (min(max(r, xmin), xmax) - xmin) / (xmax - xmin) * pw

    def sy(q: float) -> float:
        lq = math.log10(max(q, 1.0))
        return py + ph - (lq - log_min) / (log_max - log_min) * ph

    out.append(
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py - 10:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">{escape(title)}</text>'
    )

    for yv in CANDIDATE_YTICKS:
        ly = math.log10(yv)
        if log_min <= ly <= log_max:
            yy = sy(yv)
            out.append(
                f'<line x1="{px:.1f}" y1="{yy:.2f}" x2="{px + pw:.1f}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>'
            )
            out.append(
                f'<text x="{px - 8:.1f}" y="{yy + 3.5:.2f}" text-anchor="end" font-size="10.5" fill="#475569">{fmt_qps(yv)}</text>'
            )

    for xv in [0.80, 0.85, 0.90, 0.95, 0.99, 1.00]:
        xx = sx(xv)
        is_ref = xv in (0.90, 0.95, 0.99)
        dash = ' stroke-dasharray="4,3"' if is_ref else ""
        stroke = "#cbd5e1" if is_ref else "#e2e8f0"
        out.append(
            f'<line x1="{xx:.2f}" y1="{py:.1f}" x2="{xx:.2f}" y2="{py + ph:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        out.append(
            f'<text x="{xx:.2f}" y="{py + ph + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#475569">{"1.0" if xv == 1.0 else f"{xv:.2f}"}</text>'
        )

    out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34:.1f}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155">{escape(xlabel)}</text>'
    )
    clip_id = f"clip-{panel_id}"
    out.append(
        f'<defs><clipPath id="{clip_id}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath></defs>'
    )
    out.append(f'<g clip-path="url(#{clip_id})">')
    for a in reversed(algos):
        pts = [p for p in algo_pts.get(a, []) if p["recall"] >= 0.50 and p["qps"] > 0]
        if not pts:
            continue
        st = STYLE[a]
        coords = [(sx(p["recall"]), sy(p["qps"])) for p in pts]
        path_d = " ".join(
            ("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}" for i, (x, y) in enumerate(coords)
        )
        out.append(
            f'<path d="{path_d}" fill="none" stroke="{st["color"]}" stroke-width="{st["width"]}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for p, (x, y) in zip(pts, coords):
            if p["recall"] >= xmin - 0.005:
                out.append(draw_marker(st["marker"], x, y, st["r"], st["color"]))
    out.append("</g>")


def render_svg(ds: str, subtitle: str, algos: list, panels: list, out_path: str, xlabel: str):
    two_panel = len(panels) == 2
    W, H = (1120, 470) if two_panel else (680, 450)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="28" y="34" font-size="16" font-weight="700" fill="#0f172a">{escape(ds)}</text>',
        f'<text x="28" y="53" font-size="11" fill="#475569">{escape(subtitle)}</text>',
    ]
    # Legend row at y=74
    lx = 28.0
    ly = 72.0
    for a in algos:
        if all(not ppts.get(a) for _, ppts in panels):
            continue
        st = STYLE[a]
        out.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 18:.1f}" y2="{ly:.1f}" stroke="{st["color"]}" stroke-width="{st["width"]}"/>'
        )
        out.append(draw_marker(st["marker"], lx + 9.0, ly, st["r"], st["color"]))
        out.append(
            f'<text x="{lx + 24:.1f}" y="{ly + 4:.1f}" font-size="11.5" font-weight="600" fill="#1e293b">{escape(st["label"])}</text>'
        )
        lx += 28.0 + len(st["label"]) * 7.2 + 10.0

    out.append(
        '<text x="20" y="255" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155" transform="rotate(-90 20 255)">Queries / Second (QPS, log scale)</text>'
    )
    if two_panel:
        render_panel(
            out, f"{ds}-0", panels[0][0], xlabel, algos, panels[0][1], 74.0, 112.0, 466.0, 290.0
        )
        render_panel(
            out, f"{ds}-1", panels[1][0], xlabel, algos, panels[1][1], 614.0, 112.0, 466.0, 290.0
        )
    else:
        render_panel(
            out, f"{ds}-0", panels[0][0], xlabel, algos, panels[0][1], 74.0, 112.0, 570.0, 280.0
        )
    out.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")
    ET.parse(out_path)


def load_suite(src_dir: str, modes: tuple):
    by_ds = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(src_dir, "*.json"))):
        if p.endswith(".new.json"):
            continue
        d = json.load(open(p))
        by_ds[d["dataset"]][d["algorithm"]] = d
    merged = {}
    for ds, algos in sorted(by_ds.items()):
        sample = next(iter(algos.values()))
        ds_obj = {
            "dataset": ds,
            "distance": sample.get("distance"),
            "point_type": sample.get("point_type", "float"),
            "ood": bool(sample.get("ood", False)),
            "n_train": sample.get("n_train"),
            "n_test": sample.get("n_test"),
            "dim": sample.get("dim"),
            "modes": {},
            "telemetry": {},
        }
        for m in modes:
            m_algos = {}
            for a, ad in algos.items():
                raw = ad.get(m, [])
                cvs = sorted(x["cv_pct"] for x in raw if "cv_pct" in x)
                m_algos[a] = {
                    "pareto": compute_pareto(raw),
                    "raw_count": len(raw),
                    "min_bt_s": min((x["bt"] for x in raw if "bt" in x), default=None),
                    "median_cv_pct": cvs[len(cvs) // 2] if cvs else None,
                }
            ds_obj["modes"][m] = {"algorithms": m_algos}
        for a, ad in algos.items():
            ds_obj["telemetry"][a] = {
                "start": ad.get("telemetry_start"),
                "end": ad.get("telemetry_end"),
                "elapsed_s": ad.get("elapsed_s"),
                "status": ad.get("status", "OK"),
            }
        merged[ds] = ds_obj
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annb-dir", required=True)
    ap.add_argument("--vibe-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    annb = load_suite(args.annb_dir, ("1t", "batch")) if os.path.isdir(args.annb_dir) else {}
    vibe = load_suite(args.vibe_dir, ("1t",)) if os.path.isdir(args.vibe_dir) else {}

    annb_out = os.path.join(args.out_dir, "ann-benchmarks-zen5-avx512")
    vibe_out = os.path.join(args.out_dir, "vibe-zen5-avx512")
    os.makedirs(annb_out, exist_ok=True)
    os.makedirs(vibe_out, exist_ok=True)

    with open(os.path.join(annb_out, "results.json"), "w") as f:
        json.dump({"datasets": annb}, f, indent=2)
    with open(os.path.join(vibe_out, "results.json"), "w") as f:
        json.dump({"datasets": vibe}, f, indent=2)

    for ds, obj in annb.items():
        sub = f"AMD Ryzen AI MAX+ 395 (Zen 5 AVX-512) | {obj['n_train']:,} x {obj['dim']}D ({obj['distance']}) | Low-Noise governor=performance"
        p1 = {a: obj["modes"]["1t"]["algorithms"].get(a, {}).get("pareto", []) for a in ANNB_ALGOS}
        pb = {
            a: obj["modes"]["batch"]["algorithms"].get(a, {}).get("pareto", []) for a in ANNB_ALGOS
        }
        render_svg(
            ds,
            sub,
            ANNB_ALGOS,
            [("Single-Query (1T, core 2)", p1), ("Batch (All Cores)", pb)],
            os.path.join(annb_out, f"{ds}.svg"),
            "Recall@10 (epsilon = 1e-3)",
        )

    for ds, obj in vibe.items():
        tag = "OOD" if obj.get("ood") else "ID"
        sub = f"AMD Ryzen AI MAX+ 395 (Zen 5 AVX-512) | {obj['n_train']:,} x {obj['dim']}D ({obj['point_type']}/{obj['distance']}, {tag}) | Low-Noise 1T"
        p1 = {a: obj["modes"]["1t"]["algorithms"].get(a, {}).get("pareto", []) for a in VIBE_ALGOS}
        render_svg(
            ds,
            sub,
            VIBE_ALGOS,
            [("Single-Query (1T, core 2)", p1)],
            os.path.join(vibe_out, f"{ds}.svg"),
            "Recall@100 (epsilon = 1e-3)",
        )

    # Rank entries by ArcFlare speedup at >=0.95 Recall (primary) and >=0.99 Recall (secondary)
    highlights = []
    for suite_name, sdata, algos in [
        ("ANN-Benchmarks", annb, ANNB_ALGOS),
        ("VIBE", vibe, VIBE_ALGOS),
    ]:
        for ds, obj in sdata.items():
            for mode in obj["modes"]:
                amap = obj["modes"][mode]["algorithms"]
                af95 = best_qps_at(amap.get("arcflare", {}).get("pareto", []), 0.95)
                af99 = best_qps_at(amap.get("arcflare", {}).get("pareto", []), 0.99)
                best_comp95, best_name95 = 0.0, "-"
                best_comp99, best_name99 = 0.0, "-"
                for a in algos:
                    if a == "arcflare":
                        continue
                    q95 = best_qps_at(amap.get(a, {}).get("pareto", []), 0.95)
                    q99 = best_qps_at(amap.get(a, {}).get("pareto", []), 0.99)
                    if q95 > best_comp95:
                        best_comp95, best_name95 = q95, STYLE[a]["label"]
                    if q99 > best_comp99:
                        best_comp99, best_name99 = q99, STYLE[a]["label"]
                sp95 = (af95 / best_comp95) if (af95 > 0 and best_comp95 > 0) else 0.0
                sp99 = (af99 / best_comp99) if (af99 > 0 and best_comp99 > 0) else 0.0
                highlights.append(
                    {
                        "suite": suite_name,
                        "dataset": ds,
                        "mode": mode,
                        "af95": af95,
                        "comp95": best_comp95,
                        "comp95_name": best_name95,
                        "sp95": sp95,
                        "af99": af99,
                        "comp99": best_comp99,
                        "comp99_name": best_name99,
                        "sp99": sp99,
                        "score": max(sp95, sp99),
                    }
                )
    highlights.sort(key=lambda x: -x["score"])
    with open(os.path.join(args.out_dir, "top10_summary.json"), "w") as f:
        json.dump(highlights, f, indent=2)
    print(
        f"Generated reports: annb={len(annb)} datasets, vibe={len(vibe)} datasets, top_entry={highlights[0]['dataset'] if highlights else 'none'}"
    )


if __name__ == "__main__":
    main()
