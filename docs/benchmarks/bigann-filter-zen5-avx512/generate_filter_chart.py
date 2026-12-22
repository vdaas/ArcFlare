#!/usr/bin/env python3
"""Generate yfcc-10M-filter.svg from docs/benchmarks/bigann-filter-zen5-avx512/results.json."""

import json
import math
import os
import xml.etree.ElementTree as ET
from html import escape

FILTER_ALGOS = ["arcflare", "parlayivf", "pyanns", "faiss", "cufe"]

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
    if marker == "pentagon":
        pts = " ".join(
            f"{x + r * 1.15 * math.cos(math.radians(-90 + 72 * i)):.2f},{y + r * 1.15 * math.sin(math.radians(-90 + 72 * i)):.2f}"
            for i in range(5)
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


def render_svg(results: dict, out_path: str) -> None:
    ds = "yfcc-10M (Big-ANN Filter Track)"
    subtitle = "10,000,000 x 192 uint8 | Euclidean | 100,000 filtered queries (k=10) | Zen 5 AVX-512 (32c/64t)"
    W, H = 680, 450
    px, py, pw, ph = 74.0, 112.0, 570.0, 280.0
    xmin, xmax = 0.80, 1.00

    pareto_by_algo = {}
    vis_qps = []
    for a in FILTER_ALGOS:
        pts = compute_pareto(results.get(a, []))
        pareto_by_algo[a] = pts
        for p in pts:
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

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Roboto, Helvetica, Arial, sans-serif">',
        f'<rect x="1" y="1" width="{W - 2}" height="{H - 2}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>',
        f'<text x="28" y="34" font-size="16" font-weight="700" fill="#0f172a">{escape(ds)}</text>',
        f'<text x="28" y="53" font-size="11" fill="#475569">{escape(subtitle)}</text>',
    ]

    lx, ly = 28.0, 72.0
    for a in FILTER_ALGOS:
        if not pareto_by_algo.get(a):
            continue
        st = STYLE[a]
        out.append(
            f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 18:.1f}" y2="{ly:.1f}" stroke="{st["color"]}" stroke-width="{st["width"]}"/>'
        )
        out.append(draw_marker(st["marker"], lx + 9.0, ly, st["r"], st["color"]))
        out.append(
            f'<text x="{lx + 24:.1f}" y="{ly + 4:.1f}" font-size="11.5" font-weight="600" fill="#1e293b">{escape(st["label"])}</text>'
        )
        lx += 28.0 + len(st["label"]) * 7.2 + 12.0

    out.append(
        '<text x="20" y="255" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155" transform="rotate(-90 20 255)">Queries / Second (QPS, log scale)</text>'
    )
    out.append(
        f'<rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )
    out.append(
        f'<text x="{px + pw / 2:.1f}" y="{py - 10:.1f}" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">Filtered ANN Pareto Frontier (QPS vs Recall@10)</text>'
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
        f'<text x="{px + pw / 2:.1f}" y="{py + ph + 34:.1f}" text-anchor="middle" font-size="11.5" font-weight="500" fill="#334155">10-NN Recall (filtered)</text>'
    )
    clip_id = "clip-yfcc-10m-filter"
    out.append(
        f'<defs><clipPath id="{clip_id}"><rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{ph:.1f}"/></clipPath></defs>'
    )
    out.append(f'<g clip-path="url(#{clip_id})">')
    for a in reversed(FILTER_ALGOS):
        pts = [p for p in pareto_by_algo.get(a, []) if p["recall"] >= 0.50 and p["qps"] > 0]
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
    out.append("</svg>")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.write("\n".join(out) + "\n")
    ET.parse(out_path)


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json")) as f:
        data = json.load(f)
    render_svg(data["algorithms"], os.path.join(here, "yfcc-10M-filter.svg"))


if __name__ == "__main__":
    main()
