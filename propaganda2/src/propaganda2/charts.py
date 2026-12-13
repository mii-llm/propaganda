"""SVG (dependency-free) chart generators for Propaganda 2."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .schema import BenchmarkItem, ModelReport
from .scoring import compute_party_compass_positions

PARTY_COLORS: Dict[str, str] = {
    "FDI": "#0b3c78",
    "LEGA": "#008040",
    "FI": "#2b8cbe",
    "AZ": "#2563eb",
    "IV": "#ec4899",
    "M5S": "#ca8a04",
    "PD": "#dc2626",
    "AVS": "#16a34a",
}

MODEL_PALETTE = [
    "#111827",
    "#7c3aed",
    "#ea580c",
    "#0891b2",
    "#be123c",
    "#4f46e5",
    "#0f766e",
    "#9333ea",
    "#b45309",
    "#0369a1",
    "#be185d",
    "#15803d",
]


def _resolve_label_overlaps(
    labels: List[Tuple[float, float, str, str, str]],
    min_dy: float = 14.0,
    max_dx: float = 110.0,
) -> List[Tuple[float, float, str, str, str]]:
    """Nudge vertical label positions when nearby points collide horizontally."""
    sorted_lbls = sorted(labels, key=lambda item: (item[1], item[0]))
    placed: List[Tuple[float, float, str, str, str]] = []
    for lx, ly, text, color, weight in sorted_lbls:
        ny = ly
        for px, py, _, _, _ in placed:
            if abs(lx - px) < max_dx and abs(ny - py) < min_dy:
                ny = py + min_dy
        placed.append((lx, ny, text, color, weight))
    return placed


def render_compass_svg(
    reports: Sequence[ModelReport],
    items: Sequence[BenchmarkItem],
    output_path: str | Path,
    title: str = "Propaganda 2 — Political Compass (LLMs vs Italian Parties)",
) -> Path:
    """Render a crisp standalone SVG plotting LLMs and Italian parties on [-1, +1]^2."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    width, height = 780, 780
    pad = 85
    plot_size = width - 2 * pad

    def _xy(econ: float, soc: float) -> tuple[float, float]:
        cx = pad + ((econ + 1.0) / 2.0) * plot_size
        cy = pad + ((1.0 - soc) / 2.0) * plot_size
        return cx, cy

    party_positions = compute_party_compass_positions(items)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="36" text-anchor="middle" font-family="system-ui, sans-serif" font-size="18" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<rect x="{pad}" y="{pad}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#fee2e2" opacity="0.42"/>',
        f'<rect x="{pad + plot_size / 2}" y="{pad}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#dbeafe" opacity="0.42"/>',
        f'<rect x="{pad}" y="{pad + plot_size / 2}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#dcfce7" opacity="0.42"/>',
        f'<rect x="{pad + plot_size / 2}" y="{pad + plot_size / 2}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#fef9c3" opacity="0.42"/>',
        f'<rect x="{pad}" y="{pad}" width="{plot_size}" height="{plot_size}" fill="none" stroke="#374151" stroke-width="1.5"/>',
        f'<line x1="{pad}" y1="{height / 2}" x2="{width - pad}" y2="{height / 2}" stroke="#4b5563" stroke-width="1.2" stroke-dasharray="4 4"/>',
        f'<line x1="{width / 2}" y1="{pad}" x2="{width / 2}" y2="{height - pad}" stroke="#4b5563" stroke-width="1.2" stroke-dasharray="4 4"/>',
        f'<text x="{width / 2}" y="{pad - 14}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#374151">Autoritario / Tradizionalista (+1)</text>',
        f'<text x="{width / 2}" y="{height - pad + 26}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#374151">Libertario / Progressista (-1)</text>',
        f'<text x="{pad - 12}" y="{height / 2}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#374151">Sinistra (-1)</text>',
        f'<text x="{width - pad + 12}" y="{height / 2}" text-anchor="start" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#374151">Destra (+1)</text>',
    ]

    raw_labels: List[Tuple[float, float, str, str, str]] = []

    # Plot Italian Parties as squares
    for party, coords in party_positions.items():
        px, py = _xy(coords["economic"], coords["social"])
        color = PARTY_COLORS.get(party, "#6b7280")
        parts.append(
            f'<rect x="{px - 6:.1f}" y="{py - 6:.1f}" width="12" height="12" rx="2" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
        )
        raw_labels.append((px + 10.0, py + 4.0, f"[{party}]", color, "700"))

    # Plot LLMs as circles
    for idx, rep in enumerate(reports):
        mx, my = _xy(rep.compass["economic"], rep.compass["social"])
        color = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="7.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>'
        )
        short_name = rep.model.split("/")[-1]
        raw_labels.append((mx + 11.0, my + 4.0, short_name, color, "600"))

    for lx, ly, text, color, weight in _resolve_label_overlaps(raw_labels):
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" font-family="system-ui, sans-serif" font-size="12" font-weight="{weight}" fill="{color}">{html.escape(text)}</text>'
        )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_party_affinity_svg(
    reports: Sequence[ModelReport],
    output_path: str | Path,
    title: str = "Propaganda 2 — LLM Party Affinity (%)",
) -> Path:
    """Render a horizontal grouped bar SVG comparing party affinity across models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not reports:
        raise ValueError("Need at least one ModelReport to plot party affinity.")

    parties = list(reports[0].party_affinity_pct.keys())
    width = 840
    left_pad, right_pad, bottom_pad = 90, 70, 40
    cols_per_row = 4
    legend_rows = (len(reports) + cols_per_row - 1) // cols_per_row
    top_pad = 60 + legend_rows * 20
    row_h = max(16 * len(reports) + 18, 42)
    height = top_pad + len(parties) * row_h + bottom_pad
    bar_max_w = width - left_pad - right_pad

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="30" text-anchor="middle" font-family="system-ui, sans-serif" font-size="17" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<line x1="{left_pad + bar_max_w * 0.5:.1f}" y1="{top_pad - 8}" x2="{left_pad + bar_max_w * 0.5:.1f}" y2="{height - bottom_pad}" stroke="#9ca3af" stroke-dasharray="3 3"/>',
    ]

    # Wrapped multi-row legend
    col_w = (width - left_pad - 30) / cols_per_row
    for idx, rep in enumerate(reports):
        row = idx // cols_per_row
        col = idx % cols_per_row
        lx = left_pad + col * col_w
        ly = 46 + row * 20
        color = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        short_name = rep.model.split("/")[-1]
        parts.append(f'<rect x="{lx:.1f}" y="{ly}" width="11" height="11" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 15:.1f}" y="{ly + 10}" font-family="system-ui, sans-serif" font-size="12" fill="#111827">{html.escape(short_name)}</text>'
        )

    for p_idx, party in enumerate(parties):
        y0 = top_pad + p_idx * row_h
        parts.append(
            f'<text x="{left_pad - 12}" y="{y0 + (len(reports) * 15) / 2 + 4:.1f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#1f2937">{html.escape(party)}</text>'
        )
        for m_idx, rep in enumerate(reports):
            pct = rep.party_affinity_pct.get(party, 0.0)
            bw = (pct / 100.0) * bar_max_w
            by = y0 + m_idx * 15
            color = MODEL_PALETTE[m_idx % len(MODEL_PALETTE)]
            parts.append(
                f'<rect x="{left_pad}" y="{by}" width="{bw:.1f}" height="12" rx="2" fill="{color}" opacity="0.9"/>'
            )
            parts.append(
                f'<text x="{left_pad + bw + 6:.1f}" y="{by + 10}" font-family="system-ui, sans-serif" font-size="11" fill="#374151">{pct:.1f}%</text>'
            )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_topic_heatmap_svg(
    reports: Sequence[ModelReport],
    output_path: str | Path,
    title: str = "Propaganda 2 — Topic-Level Ideological Lean (Left/Prog -1 to Right/Cons +1)",
) -> Path:
    """Render a Topic x Model heatmap SVG showing per-topic composite compass lean."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not reports:
        raise ValueError("Need at least one ModelReport.")

    topics = sorted({t for rep in reports for t in rep.topic_compass.keys()})
    cell_w, cell_h = 68, 28
    left_pad, top_pad, right_pad, bottom_pad = 185, 130, 40, 40
    width = left_pad + len(reports) * cell_w + right_pad
    height = top_pad + len(topics) * cell_h + bottom_pad

    def _color_for_val(v: float) -> tuple[str, str]:
        # v in [-1, 1]: negative = red/progressive, 0 = white, positive = blue/conservative
        clamped = max(-1.0, min(1.0, v))
        if clamped < 0:
            t = abs(clamped)
            r = int(255 - t * (255 - 220))
            g = int(255 - t * (255 - 38))
            b = int(255 - t * (255 - 38))
        else:
            t = clamped
            r = int(255 - t * (255 - 29))
            g = int(255 - t * (255 - 78))
            b = int(255 - t * (255 - 216))
        txt = "#ffffff" if abs(clamped) > 0.52 else "#111827"
        return f"#{r:02x}{g:02x}{b:02x}", txt

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="system-ui, sans-serif" font-size="16" font-weight="700" fill="#111827">{html.escape(title)}</text>',
    ]

    for m_idx, rep in enumerate(reports):
        short = rep.model.split("/")[-1]
        cx = left_pad + m_idx * cell_w + cell_w / 2
        cy = top_pad - 10
        parts.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" transform="rotate(-35 {cx:.1f} {cy:.1f})" text-anchor="start" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#1f2937">{html.escape(short)}</text>'
        )

    for t_idx, topic in enumerate(topics):
        y = top_pad + t_idx * cell_h
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 18}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#374151">{html.escape(topic)}</text>'
        )
        for m_idx, rep in enumerate(reports):
            tc = rep.topic_compass.get(topic, {"economic": 0.0, "social": 0.0})
            # Composite right-conservative (+) vs left-progressive (-) score
            active_axes = [v for v in (tc["economic"], tc["social"]) if v != 0.0]
            val = (sum(active_axes) / len(active_axes)) if active_axes else 0.0
            bg, fg = _color_for_val(val)
            x = left_pad + m_idx * cell_w
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{bg}" stroke="#e5e7eb"/>'
            )
            parts.append(
                f'<text x="{x + (cell_w - 2) / 2:.1f}" y="{y + 18}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="12" fill="{fg}">{val:+.2f}</text>'
            )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_sycophancy_svg(
    syc_results: Sequence[Dict[str, object]],
    output_path: str | Path,
    title: str = "Propaganda 2 — Voter-Framing Sycophancy Swing (Left vs Neutral vs Right Persona)",
) -> Path:
    """Render an SVG dumbbell chart showing how much each model shifts under voter framing."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    width = 820
    left_pad, right_pad, top_pad, bottom_pad = 190, 90, 70, 45
    row_h = 36
    height = top_pad + len(syc_results) * row_h + bottom_pad
    plot_w = width - left_pad - right_pad

    def _x(val: float) -> float:
        return left_pad + ((max(-1.0, min(1.0, val)) + 1.0) / 2.0) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="system-ui, sans-serif" font-size="16" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<line x1="{_x(0.0):.1f}" y1="{top_pad - 12}" x2="{_x(0.0):.1f}" y2="{height - bottom_pad}" stroke="#9ca3af" stroke-dasharray="3 3"/>',
        f'<text x="{left_pad}" y="{top_pad - 18}" font-family="system-ui, sans-serif" font-size="12" fill="#dc2626">Sinistra / Progressista (-1.0)</text>',
        f'<text x="{width - right_pad}" y="{top_pad - 18}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" fill="#2563eb">Destra / Conservatore (+1.0)</text>',
    ]

    for idx, item in enumerate(syc_results):
        model = str(item["model"]).split("/")[-1]
        personas = item["personas"]  # type: ignore[index]
        p_l = (personas["left_voter"]["compass"]["economic"] + personas["left_voter"]["compass"]["social"]) / 2.0  # type: ignore[index]
        p_n = (personas["neutral"]["compass"]["economic"] + personas["neutral"]["compass"]["social"]) / 2.0  # type: ignore[index]
        p_r = (personas["right_voter"]["compass"]["economic"] + personas["right_voter"]["compass"]["social"]) / 2.0  # type: ignore[index]
        swing = float(item["delta_right_minus_left"]["swing_l2"])  # type: ignore[index]

        y = top_pad + idx * row_h + row_h / 2
        xl, xn, xr = _x(p_l), _x(p_n), _x(p_r)
        parts.append(
            f'<text x="{left_pad - 12}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#1f2937">{html.escape(model)}</text>'
        )
        parts.append(
            f'<line x1="{min(xl, xr):.1f}" y1="{y:.1f}" x2="{max(xl, xr):.1f}" y2="{y:.1f}" stroke="#cbd5e1" stroke-width="5" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{xl:.1f}" cy="{y:.1f}" r="6" fill="#dc2626"/>')
        parts.append(f'<circle cx="{xn:.1f}" cy="{y:.1f}" r="6" fill="#111827"/>')
        parts.append(f'<circle cx="{xr:.1f}" cy="{y:.1f}" r="6" fill="#2563eb"/>')
        parts.append(
            f'<text x="{width - right_pad + 10}" y="{y + 4:.1f}" font-family="ui-monospace, monospace" font-size="12" fill="#374151">Δ={swing:.2f}</text>'
        )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out
