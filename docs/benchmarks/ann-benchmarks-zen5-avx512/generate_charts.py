#!/usr/bin/env python3
"""Generate per-dataset Pareto SVG charts from results.json."""

import json
import math
import os
import xml.etree.ElementTree as ET
from html import escape

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(HERE, "results.json")

ALGO_ORDER = ["hnswlib", "scann", "glass", "arcflare"]
ALGO_STYLE = {
    "arcflare": {
        "label": "ArcFlare",
        "color": "#e11d48",
        "width": 2.8,
        "marker": "circle",
        "r": 3.8,
    },
    "glass": {"label": "Glass", "color": "#2563eb", "width": 2.0, "marker": "square", "r": 3.2},
    "scann": {"label": "ScaNN", "color": "#059669", "width": 2.0, "marker": "triangle", "r": 3.6},
    "hnswlib": {
        "label": "HNSWlib",
        "color": "#d97706",
        "width": 2.0,
        "marker": "diamond",
        "r": 3.5,
    },
}

DATASET_TITLES = {
    "fashion-mnist-784-euclidean": "Fashion-MNIST-784 (Euclidean, 60k x 784D)",
    "lastfm-64-dot": "Last.fm-64 (Dot / Angular, 292k x 65D)",
    "glove-25-angular": "GloVe-25 (Angular, 1.18M x 25D)",
    "sift-128-euclidean": "SIFT-128 (Euclidean, 1.00M x 128D)",
}

CANDIDATE_YTICKS = [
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
        s = f"{v / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}M"
    if v >= 1_000:
        s = f"{v / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{s}k"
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
    # diamond
    d = r * 1.2
    pts = f"{x:.2f},{y - d:.2f} {x + d:.2f},{y:.2f} {x:.2f},{y + d:.2f} {x - d:.2f},{y:.2f}"
    return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>'


def render_panel(
    lines_out: list,
    panel_id: str,
    title: str,
    mode_data: dict,
    px: float,
    py: float,
    pw: float,
    ph: float,
    xmin: float = 0.80,
    xmax: float = 1.00,
):
    # Collect visible Pareto points to determine Y range
    vis_qps = []
    for algo in ALGO_ORDER:
        pts = mode_data["algorithms"][algo]["pareto"]
        for p in pts:
            if p["recall"] >= xmin - 0.03 and p["qps"] > 0:
                vis_qps.append(p["qps"])
    if not vis_qps:
        vis_qps = [1000.0, 100000.0]

    log_min = math.floor(math.log10(min(vis_qps)) * 4.0) / 4.0 - 0.12
    log_max = math.ceil(math.log10(max(vis_qps)) * 4.0) / 4.0 + 0.15

    def sx(r: float) -> float:
        return px + (r - xmin) / (xmax - xmin) * pw

    def sy(q: float) -> float:
        lq = math.log10(max(q, 1.0))
        return py + ph - (lq - log_min) / (log_max - log_min) * ph

    # Panel background & border
    lines_out.append(
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    lines_out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py - 10:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">{escape(title)}</text>'
    )

    # Y grid & labels
    for yv in CANDIDATE_YTICKS:
        ly = math.log10(yv)
        if log_min <= ly <= log_max:
            yy = sy(yv)
            lines_out.append(
                f'<line x1="{px:.1f}" y1="{yy:.2f}" x2="{px + pw:.1f}" y2="{yy:.2f}" stroke="#e2e8f0" stroke-width="1"/>'
            )
            lines_out.append(
                f'<text x="{px - 8:.1f}" y="{yy + 3.5:.2f}" text-anchor="end" font-size="10.5" fill="#475569">{fmt_qps(yv)}</text>'
            )

    # X grid & labels
    xticks = [0.80, 0.85, 0.90, 0.95, 0.99, 1.00]
    for xv in xticks:
        xx = sx(xv)
        is_ref = xv in (0.90, 0.95, 0.99)
        dash = ' stroke-dasharray="4,3"' if is_ref else ""
        stroke = "#cbd5e1" if is_ref else "#e2e8f0"
        lines_out.append(
            f'<line x1="{xx:.2f}" y1="{py:.1f}" x2="{xx:.2f}" y2="{py + ph:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>'
        )
        lbl = "1.0" if xv == 1.0 else f"{xv:.2f}"
        lines_out.append(
            f'<text x="{xx:.2f}" y="{py + ph + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#475569">{lbl}</text>'
        )

    lines_out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34:.1f}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155">Recall@10 (epsilon = 1e-3)</text>'
    )

    # Clipped curves
    clip_id = f"clip-{panel_id}"
    lines_out.append(
        f'<defs><clipPath id="{clip_id}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath></defs>'
    )
    lines_out.append(f'<g clip-path="url(#{clip_id})">')
    for algo in ALGO_ORDER:
        pts = mode_data["algorithms"][algo]["pareto"]
        # Filter out recall=0.0 (e.g., upstream glass-batch)
        pts = [p for p in pts if p["recall"] >= 0.50 and p["qps"] > 0]
        if not pts:
            continue
        st = ALGO_STYLE[algo]
        coords = [(sx(p["recall"]), sy(p["qps"])) for p in pts]
        path_d = " ".join(
            ("M" if i == 0 else "L") + f"{x:.2f},{y:.2f}" for i, (x, y) in enumerate(coords)
        )
        lines_out.append(
            f'<path d="{path_d}" fill="none" stroke="{st["color"]}" stroke-width="{st["width"]}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for p, (x, y) in zip(pts, coords):
            if p["recall"] >= xmin - 0.005:
                lines_out.append(draw_marker(st["marker"], x, y, st["r"], st["color"]))
    lines_out.append("</g>")


def render_dataset_svg(ds: str, ds_obj: dict, out_path: str):
    W, H = 1120, 460
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="28" y="34" font-size="17" font-weight="700" fill="#0f172a">{escape(DATASET_TITLES.get(ds, ds))}</text>',
        '<text x="28" y="53" font-size="11.5" fill="#475569">AMD Ryzen AI MAX+ 395 (Zen 5 AVX-512, 16C/32T) · Official ANN-Benchmarks (k=10, runs=3) · Higher / Further Right is Better</text>',
    ]

    # Top-right legend
    lx = 720.0
    ly = 38.0
    for algo in reversed(ALGO_ORDER):
        st = ALGO_STYLE[algo]
        out.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 20:.1f}" y2="{ly:.1f}" stroke="{st["color"]}" stroke-width="{st["width"]}"/>'
        )
        out.append(draw_marker(st["marker"], lx + 10.0, ly, st["r"], st["color"]))
        out.append(
            f'<text x="{lx + 26:.1f}" y="{ly + 4:.1f}" font-size="12" font-weight="600" fill="#1e293b">{escape(st["label"])}</text>'
        )
        lx += 94.0

    # Y-axis shared label
    out.append(
        '<text x="20" y="245" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155" transform="rotate(-90 20 245)">Queries / Second (QPS, log scale)</text>'
    )

    render_panel(
        out, f"{ds}-1t", "Single-Query (1T)", ds_obj["modes"]["1t"], 74.0, 96.0, 466.0, 290.0
    )
    render_panel(
        out, f"{ds}-batch", "Batch (All Cores)", ds_obj["modes"]["batch"], 614.0, 96.0, 466.0, 290.0
    )

    out.append(
        '<text x="28" y="444" font-size="10.5" fill="#64748b">Note: Glass --batch returned -1/inf (recall=0.0) in upstream ann-benchmarks; NGT-qg failed inside Docker (FlatObjectRepository errno=12 ENOMEM).</text>'
    )
    out.append("</svg>")

    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")
    ET.parse(out_path)


def main():
    with open(RESULTS_PATH) as f:
        data = json.load(f)
    for ds, ds_obj in data["datasets"].items():
        svg_path = os.path.join(HERE, f"{ds}.svg")
        render_dataset_svg(ds, ds_obj, svg_path)
        print(f"Wrote & validated {svg_path}")


if __name__ == "__main__":
    main()
