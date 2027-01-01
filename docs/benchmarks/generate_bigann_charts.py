#!/usr/bin/env python3
"""Generate Pareto SVGs for Big-ANN Benchmarks tracks (Filter, OOD, Sparse, Streaming)."""

from __future__ import annotations

import argparse
import json
import math
import os
import xml.etree.ElementTree as ET
from html import escape

TRACK_DEFAULTS = {
    "filter": {
        "dir": "bigann-filter-zen5-avx512",
        "title": "{dataset} (Big-ANN Filter Track)",
        "subtitle": "10,000,000 x 192 uint8 | Euclidean | 100,000 filtered queries (k=10) | Zen 5 AVX-512",
        "panel_title": "Filtered ANN Pareto Frontier (QPS vs Recall@10)",
        "xlabel": "10-NN Recall (filtered)",
        "out_svg": "yfcc-10M-filter.svg",
    },
    "ood": {
        "dir": "bigann-ood-zen5-avx512",
        "title": "{dataset} (Big-ANN OOD Track)",
        "subtitle": "Out-of-Distribution Cross-Modal Queries (k=10) | Zen 5 AVX-512",
        "panel_title": "OOD ANN Pareto Frontier (QPS vs Recall@10)",
        "xlabel": "10-NN Recall (OOD)",
        "out_svg": "text2image-10M-ood.svg",
    },
    "sparse": {
        "dir": "bigann-sparse-zen5-avx512",
        "title": "{dataset} (Big-ANN Sparse Track)",
        "subtitle": "Sparse Inner-Product Vectors (k=10) | Zen 5 AVX-512",
        "panel_title": "Sparse ANN Pareto Frontier (QPS vs Recall@10)",
        "xlabel": "10-NN Recall (Sparse)",
        "out_svg": "sparse-1M-sparse.svg",
    },
    "streaming": {
        "dir": "bigann-streaming-zen5-avx512",
        "title": "{dataset} (Big-ANN Streaming Track)",
        "subtitle": "Dynamic Insert / Delete + Search (k=10) | Zen 5 AVX-512",
        "panel_title": "Streaming ANN Pareto Frontier (QPS vs Recall@10)",
        "xlabel": "10-NN Recall (Streaming)",
        "out_svg": "msturing-streaming.svg",
    },
}

STYLE = {
    "arcflare": {
        "label": "ArcFlare",
        "color": "#e11d48",
        "width": 2.8,
        "marker": "circle",
        "r": 3.8,
    },
    "parlayivf": {
        "label": "ParlayIVF",
        "color": "#2563eb",
        "width": 2.0,
        "marker": "square",
        "r": 3.2,
    },
    "pyanns": {"label": "PyANNS", "color": "#7c3aed", "width": 2.0, "marker": "pentagon", "r": 3.4},
    "faiss": {"label": "FAISS", "color": "#ea580c", "width": 2.0, "marker": "cross", "r": 3.4},
    "cufe": {"label": "CUFE", "color": "#059669", "width": 2.0, "marker": "triangle", "r": 3.6},
    "puck": {"label": "Puck", "color": "#0891b2", "width": 2.0, "marker": "hexagon", "r": 3.3},
    "wm_filter": {
        "label": "WM-Filter",
        "color": "#d97706",
        "width": 2.0,
        "marker": "diamond",
        "r": 3.5,
    },
    "dhq": {"label": "DHQ", "color": "#4f46e5", "width": 2.0, "marker": "triangle", "r": 3.5},
    "fdufilterdiskann": {
        "label": "FDU-FilterDiskANN",
        "color": "#0d9488",
        "width": 2.0,
        "marker": "diamond",
        "r": 3.5,
    },
    "roargraph": {
        "label": "RoarGraph",
        "color": "#7c3aed",
        "width": 2.0,
        "marker": "pentagon",
        "r": 3.4,
    },
    "diskann": {"label": "DiskANN", "color": "#2563eb", "width": 2.0, "marker": "square", "r": 3.2},
    "freshdiskann": {
        "label": "FreshDiskANN",
        "color": "#0891b2",
        "width": 2.0,
        "marker": "hexagon",
        "r": 3.3,
    },
    "spfresh": {
        "label": "SPFresh",
        "color": "#059669",
        "width": 2.0,
        "marker": "triangle",
        "r": 3.6,
    },
    "linscan": {
        "label": "LinScan",
        "color": "#2563eb",
        "width": 2.0,
        "marker": "square",
        "r": 3.2,
    },
    "seismic": {
        "label": "Seismic",
        "color": "#7c3aed",
        "width": 2.0,
        "marker": "pentagon",
        "r": 3.4,
    },
    "glass": {"label": "Glass", "color": "#2563eb", "width": 2.0, "marker": "square", "r": 3.2},
    "scann": {"label": "ScaNN", "color": "#059669", "width": 2.0, "marker": "triangle", "r": 3.6},
}

FALLBACK_PALETTE = [
    ("#0284c7", "square"),
    ("#9333ea", "pentagon"),
    ("#0d9488", "triangle"),
    ("#ca8a04", "diamond"),
    ("#4f46e5", "hexagon"),
    ("#be123c", "cross"),
]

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
]


def get_style(algo: str, fallback_idx: int) -> dict:
    if algo in STYLE:
        return STYLE[algo]
    color, marker = FALLBACK_PALETTE[fallback_idx % len(FALLBACK_PALETTE)]
    return {"label": algo, "color": color, "width": 2.0, "marker": marker, "r": 3.3}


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
    clean.sort(key=lambda p: (-p["recall"], -p["qps"]))
    frontier = []
    max_qps = -1.0
    for p in clean:
        if p["qps"] > max_qps:
            frontier.append(p)
            max_qps = p["qps"]
    frontier.sort(key=lambda p: p["recall"])
    return frontier


def render_recall_bar_svg(track: str, data: dict, out_path: str) -> None:
    meta = TRACK_DEFAULTS[track]
    ds_name = data.get("dataset", track)
    title = meta["title"].format(dataset=ds_name)
    subtitle = data.get(
        "subtitle",
        "Dynamic Insert / Delete + Search (clustered_runbook.yaml, k=10) | Zen 5 AVX-512",
    )
    algos_dict = data.get("algorithms", {})

    rows = []
    fallback_idx = 0
    for a in sorted(algos_dict.keys()):
        pts = algos_dict[a]
        max_r = max((p.get("recall", 0.0) for p in pts), default=0.0)
        st = get_style(a, fallback_idx)
        if a not in STYLE:
            fallback_idx += 1
        rows.append((a, st, max_r))
    rows.sort(key=lambda x: (-x[2], 0 if x[0] == "arcflare" else 1))

    W = 680
    bar_h = 30
    gap = 14
    px, py = 130.0, 96.0
    pw = 500.0
    ph = max(120.0, len(rows) * (bar_h + gap) + 16.0)
    H = int(py + ph + 54.0)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="28" y="34" font-size="16" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="28" y="53" font-size="11" fill="#475569">{escape(subtitle)}</text>',
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>',
        f'<text x="{px + pw / 2:.1f}" y="{py - 10:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Max Mean Step-wise Recall@10 (QPS not reported by runbook)</text>',
    ]
    for xv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = px + xv * pw
        out.append(
            f'<line x1="{xx:.2f}" y1="{py:.1f}" x2="{xx:.2f}" y2="{py + ph:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{xx:.2f}" y="{py + ph + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#475569">{xv:.1f}</text>'
        )
    out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34:.1f}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155">Mean Step-wise 10-NN Recall</text>'
    )

    for idx, (a, st, max_r) in enumerate(rows):
        by = py + 12.0 + idx * (bar_h + gap)
        bw = max(2.0, min(1.0, max_r) * pw)
        out.append(
            f'<text x="{px - 10:.1f}" y="{by + bar_h * 0.66:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{escape(st["label"])}</text>'
        )
        out.append(
            f'<rect x="{px:.1f}" y="{by:.1f}" width="{bw:.2f}" height="{bar_h}" rx="4" fill="{st["color"]}" opacity="0.9"/>'
        )
        tx = px + bw + 6.0 if bw < pw - 56.0 else px + bw - 50.0
        tfill = "#0f172a" if bw < pw - 56.0 else "#ffffff"
        out.append(
            f'<text x="{tx:.2f}" y="{by + bar_h * 0.66:.1f}" font-size="11.5" font-weight="600" fill="{tfill}">{max_r:.4f}</text>'
        )

    out.append("</svg>")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")
    ET.parse(out_path)


def render_track_svg(track: str, data: dict, out_path: str) -> None:
    algos_dict = data.get("algorithms", {})
    has_qps = any(p.get("qps", 0.0) > 0.0 for pts in algos_dict.values() for p in pts)
    if not has_qps:
        render_recall_bar_svg(track, data, out_path)
        return
    meta = TRACK_DEFAULTS[track]
    ds_name = data.get("dataset", track)
    title = meta["title"].format(dataset=ds_name)
    subtitle = data.get("subtitle", meta["subtitle"])

    ordered_algos = ["arcflare"] if "arcflare" in algos_dict else []
    for a in sorted(algos_dict.keys()):
        if a != "arcflare":
            ordered_algos.append(a)

    W = 680
    xmin, xmax = 0.80, 1.00

    pareto_by_algo = {}
    style_by_algo = {}
    vis_qps = []
    fallback_idx = 0
    for a in ordered_algos:
        pts = compute_pareto(algos_dict.get(a, []))
        pareto_by_algo[a] = pts
        style_by_algo[a] = get_style(a, fallback_idx)
        if a not in STYLE:
            fallback_idx += 1
        for p in pts:
            if p["recall"] >= xmin - 0.03 and p["qps"] > 0:
                vis_qps.append(p["qps"])
    if not vis_qps:
        vis_qps = [1000.0, 100000.0]

    # Wrap legend cleanly
    legend_items = []
    lx, ly = 28.0, 72.0
    max_x = W - 28.0
    rows = 1
    for a in ordered_algos:
        if not pareto_by_algo.get(a):
            continue
        st = style_by_algo[a]
        item_w = 28.0 + len(st["label"]) * 7.2 + 12.0
        if lx > 28.0 and lx + item_w > max_x:
            lx = 28.0
            ly += 18.0
            rows += 1
        legend_items.append((lx, ly, st))
        lx += item_w

    extra_h = (rows - 1) * 18.0
    H = 450 + int(extra_h)
    px, py, pw, ph = 74.0, 112.0 + extra_h, 570.0, 280.0

    log_min = math.floor(math.log10(min(vis_qps)) * 4.0) / 4.0 - 0.12
    log_max = math.ceil(math.log10(max(vis_qps)) * 4.0) / 4.0 + 0.15

    def sx(r: float) -> float:
        return px + (min(max(r, xmin), xmax) - xmin) / (xmax - xmin) * pw

    def sy(q: float) -> float:
        lq = math.log10(max(q, 1.0))
        return py + ph - (lq - log_min) / (log_max - log_min) * ph

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="28" y="34" font-size="16" font-weight="700" fill="#0f172a">{escape(title)}</text>',
        f'<text x="28" y="53" font-size="11" fill="#475569">{escape(subtitle)}</text>',
    ]
    for ix, iy, st in legend_items:
        out.append(
            f'<line x1="{ix:.1f}" y1="{iy:.1f}" x2="{ix + 18:.1f}" y2="{iy:.1f}" stroke="{st["color"]}" stroke-width="{st["width"]}"/>'
        )
        out.append(draw_marker(st["marker"], ix + 9.0, iy, st["r"], st["color"]))
        out.append(
            f'<text x="{ix + 24:.1f}" y="{iy + 4:.1f}" font-size="11.5" font-weight="600" fill="#1e293b">{escape(st["label"])}</text>'
        )

    y_mid = py + ph / 2.0
    out.append(
        f'<text x="20" y="{y_mid:.1f}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155" transform="rotate(-90 20 {y_mid:.1f})">Queries / Second (QPS, log scale)</text>'
    )
    out.append(
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py - 10:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">{escape(meta["panel_title"])}</text>'
    )

    for yv in CANDIDATE_YTICKS:
        ly_val = math.log10(yv)
        if log_min <= ly_val <= log_max:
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
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34:.1f}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155">{escape(meta["xlabel"])}</text>'
    )
    clip_id = f"clip-bigann-{track}"
    out.append(
        f'<defs><clipPath id="{clip_id}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath></defs>'
    )
    out.append(f'<g clip-path="url(#{clip_id})">')
    for a in reversed(ordered_algos):
        pts = [p for p in pareto_by_algo.get(a, []) if p["recall"] >= 0.50 and p["qps"] > 0]
        if not pts:
            continue
        st = style_by_algo[a]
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
    out.append("</svg>")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")
    ET.parse(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["all", *TRACK_DEFAULTS.keys()], default="all")
    ap.add_argument("--results", default="", help="Optional path to results.json (single track)")
    ap.add_argument("--out-svg", default="", help="Optional output SVG path (single track)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    tracks = list(TRACK_DEFAULTS.keys()) if args.track == "all" else [args.track]
    generated = 0
    for t in tracks:
        meta = TRACK_DEFAULTS[t]
        res_path = args.results or os.path.join(here, meta["dir"], "results.json")
        if not os.path.isfile(res_path):
            continue
        with open(res_path) as f:
            data = json.load(f)
        out_svg = args.out_svg or os.path.join(here, meta["dir"], meta["out_svg"])
        render_track_svg(t, data, out_svg)
        generated += 1
        print(f"Generated & validated {out_svg}")
    if generated == 0:
        print("No Big-ANN results.json found to render.")


if __name__ == "__main__":
    main()
