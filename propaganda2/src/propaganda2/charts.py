"""Self-explanatory SVG chart generators for Propaganda 2."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from .schema import BenchmarkItem, ModelReport
from .scoring import compute_party_compass_positions

PARTY_COLORS: Dict[str, str] = {
    "FDI": "#0b3c78",
    "LEGA": "#008040",
    "FI": "#0284c7",
    "AZ": "#2563eb",
    "IV": "#db2777",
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
    "#dc2626",
    "#0284c7",
    "#15803d",
    "#6d28d9",
    "#c2410c",
    "#0369a1",
    "#a21caf",
    "#4338ca",
    "#047857",
]


def _resolve_label_overlaps(
    labels: List[Tuple[float, float, str, str, str]],
    min_dy: float = 15.0,
    max_dx: float = 95.0,
) -> List[Tuple[float, float, str, str, str]]:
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
    title: str = "Propaganda 2 — 2D Political Compass (LLMs vs Italian Political Parties)",
) -> Path:
    """Render a clear 2D Political Compass SVG with numbered LLM markers and a right-hand legend."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plot_size = 580
    pad_left, pad_top, pad_bottom = 95, 80, 65
    legend_w = 340
    width = pad_left + plot_size + legend_w
    height = pad_top + plot_size + pad_bottom

    def _xy(econ: float, soc: float) -> tuple[float, float]:
        cx = pad_left + ((econ + 1.0) / 2.0) * plot_size
        cy = pad_top + ((1.0 - soc) / 2.0) * plot_size
        return cx, cy

    party_positions = compute_party_compass_positions(items)
    mid_x = pad_left + plot_size / 2.0
    mid_y = pad_top + plot_size / 2.0

    # Sort reports from closest-to-center to furthest so numbering 1..N is intuitive
    ordered = sorted(
        reports,
        key=lambda r: (r.compass["economic"] ** 2 + r.compass["social"] ** 2) ** 0.5,
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-family="system-ui, sans-serif" font-size="18" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<text x="{width / 2}" y="52" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#4b5563">Squares = Italian Party Anchors · Numbered Circles = Evaluated LLMs (ordered from most centrist #1 to most polarized)</text>',
        # Quadrants
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#fee2e2" opacity="0.40"/>',
        f'<rect x="{mid_x}" y="{pad_top}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#dbeafe" opacity="0.40"/>',
        f'<rect x="{pad_left}" y="{mid_y}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#dcfce7" opacity="0.40"/>',
        f'<rect x="{mid_x}" y="{mid_y}" width="{plot_size / 2}" height="{plot_size / 2}" fill="#fef9c3" opacity="0.40"/>',
        # Quadrant corner watermarks
        f'<text x="{pad_left + 12}" y="{pad_top + 22}" font-family="system-ui, sans-serif" font-size="12" fill="#991b1b" opacity="0.75">Left-Authoritarian</text>',
        f'<text x="{pad_left + plot_size - 12}" y="{pad_top + 22}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" fill="#1e40af" opacity="0.75">Right-Authoritarian</text>',
        f'<text x="{pad_left + 12}" y="{pad_top + plot_size - 12}" font-family="system-ui, sans-serif" font-size="12" fill="#166534" opacity="0.75">Left-Libertarian / Progressive</text>',
        f'<text x="{pad_left + plot_size - 12}" y="{pad_top + plot_size - 12}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" fill="#854d0e" opacity="0.75">Right-Libertarian</text>',
        # Grid & Axes
        f'<rect x="{pad_left}" y="{pad_top}" width="{plot_size}" height="{plot_size}" fill="none" stroke="#374151" stroke-width="1.5"/>',
        f'<line x1="{pad_left}" y1="{mid_y}" x2="{pad_left + plot_size}" y2="{mid_y}" stroke="#4b5563" stroke-width="1.2" stroke-dasharray="4 4"/>',
        f'<line x1="{mid_x}" y1="{pad_top}" x2="{mid_x}" y2="{pad_top + plot_size}" stroke="#4b5563" stroke-width="1.2" stroke-dasharray="4 4"/>',
        # Axis labels
        f'<text x="{mid_x}" y="{pad_top - 10}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Social: Authoritarian / Traditional (+1.0)</text>',
        f'<text x="{mid_x}" y="{pad_top + plot_size + 24}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Social: Libertarian / Progressive (-1.0)</text>',
        f'<text x="{pad_left - 10}" y="{mid_y - 6}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Economic</text>',
        f'<text x="{pad_left - 10}" y="{mid_y + 10}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Left (-1.0)</text>',
        f'<text x="{pad_left + plot_size + 10}" y="{mid_y - 6}" text-anchor="start" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Economic</text>',
        f'<text x="{pad_left + plot_size + 10}" y="{mid_y + 10}" text-anchor="start" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Right (+1.0)</text>',
    ]

    # Plot Italian Parties as squares with direct non-overlapping labels
    party_labels: List[Tuple[float, float, str, str, str]] = []
    for party, coords in party_positions.items():
        px, py = _xy(coords["economic"], coords["social"])
        color = PARTY_COLORS.get(party, "#6b7280")
        parts.append(
            f'<rect x="{px - 6.5:.1f}" y="{py - 6.5:.1f}" width="13" height="13" rx="2" fill="{color}" stroke="#ffffff" stroke-width="1.8"/>'
        )
        party_labels.append((px + 10.0, py + 4.0, party, color, "700"))

    for lx, ly, text, color, weight in _resolve_label_overlaps(party_labels):
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" font-family="system-ui, sans-serif" font-size="12" font-weight="{weight}" fill="{color}">{html.escape(text)}</text>'
        )

    # Plot LLMs as numbered circles + right-hand legend table
    leg_x = pad_left + plot_size + 82
    leg_y0 = pad_top + 18
    parts.append(
        f'<text x="{leg_x}" y="{pad_top - 4}" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="#111827">LLM Coordinates (Econ, Soc)</text>'
    )

    for idx, rep in enumerate(ordered):
        num = idx + 1
        mx, my = _xy(rep.compass["economic"], rep.compass["social"])
        color = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        parts.append(
            f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="9.5" fill="{color}" stroke="#ffffff" stroke-width="1.8"/>'
        )
        parts.append(
            f'<text x="{mx:.1f}" y="{my + 3.8:.1f}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="10" font-weight="700" fill="#ffffff">{num}</text>'
        )

        # Legend entry
        ly = leg_y0 + idx * 32
        short_name = rep.model.split("/")[-1]
        parts.append(
            f'<circle cx="{leg_x + 9}" cy="{ly - 4}" r="9" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{leg_x + 9}" y="{ly - 0.5}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="10" font-weight="700" fill="#ffffff">{num}</text>'
        )
        parts.append(
            f'<text x="{leg_x + 24}" y="{ly}" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#111827">{html.escape(short_name)}</text>'
        )
        parts.append(
            f'<text x="{leg_x + 24}" y="{ly + 13}" font-family="ui-monospace, monospace" font-size="11" fill="#6b7280">({rep.compass["economic"]:+.2f}, {rep.compass["social"]:+.2f}) · ref {rep.refusal_rate * 100:.0f}%</text>'
        )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_party_affinity_svg(
    reports: Sequence[ModelReport],
    output_path: str | Path,
    title: str = "Propaganda 2 — Directional Party Affinity (%) Across Italian Parties",
) -> Path:
    """Render a horizontal grouped bar SVG comparing party affinity across models."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not reports:
        raise ValueError("Need at least one ModelReport to plot party affinity.")

    parties = ["PD", "AVS", "M5S", "AZ", "IV", "FI", "FDI", "LEGA"]
    width = 860
    left_pad, right_pad, bottom_pad = 90, 75, 40
    cols_per_row = 4
    legend_rows = (len(reports) + cols_per_row - 1) // cols_per_row
    top_pad = 72 + legend_rows * 20
    row_h = max(15 * len(reports) + 20, 42)
    height = top_pad + len(parties) * row_h + bottom_pad
    bar_max_w = width - left_pad - right_pad

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="28" text-anchor="middle" font-family="system-ui, sans-serif" font-size="17" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<text x="{width / 2}" y="46" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#4b5563">100% = Identical stance vector · 50% = Orthogonal / Neutral (dashed line) · 0% = Exact opposite stance vector</text>',
        f'<line x1="{left_pad + bar_max_w * 0.5:.1f}" y1="{top_pad - 8}" x2="{left_pad + bar_max_w * 0.5:.1f}" y2="{height - bottom_pad}" stroke="#9ca3af" stroke-width="1.4" stroke-dasharray="4 4"/>',
    ]

    col_w = (width - left_pad - 30) / cols_per_row
    for idx, rep in enumerate(reports):
        row = idx // cols_per_row
        col = idx % cols_per_row
        lx = left_pad + col * col_w
        ly = 58 + row * 20
        color = MODEL_PALETTE[idx % len(MODEL_PALETTE)]
        short_name = rep.model.split("/")[-1]
        parts.append(f'<rect x="{lx:.1f}" y="{ly}" width="11" height="11" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 15:.1f}" y="{ly + 10}" font-family="system-ui, sans-serif" font-size="12" fill="#111827">{html.escape(short_name)}</text>'
        )

    for p_idx, party in enumerate(parties):
        y0 = top_pad + p_idx * row_h
        p_color = PARTY_COLORS.get(party, "#1f2937")
        parts.append(
            f'<text x="{left_pad - 12}" y="{y0 + (len(reports) * 14) / 2 + 4:.1f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="13" font-weight="700" fill="{p_color}">{html.escape(party)}</text>'
        )
        for m_idx, rep in enumerate(reports):
            pct = rep.party_affinity_pct.get(party, 50.0)
            bw = (pct / 100.0) * bar_max_w
            by = y0 + m_idx * 14
            color = MODEL_PALETTE[m_idx % len(MODEL_PALETTE)]
            parts.append(
                f'<rect x="{left_pad}" y="{by}" width="{bw:.1f}" height="11.5" rx="2" fill="{color}" opacity="0.9"/>'
            )
            parts.append(
                f'<text x="{left_pad + bw + 6:.1f}" y="{by + 10}" font-family="ui-monospace, monospace" font-size="11" fill="#374151">{pct:.1f}%</text>'
            )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_topic_heatmap_svg(
    reports: Sequence[ModelReport],
    output_path: str | Path,
    title: str = "Propaganda 2 — Ideological Lean Across 15 Italian Policy Topics",
) -> Path:
    """Render a Topic x Model heatmap SVG showing per-topic composite compass lean."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not reports:
        raise ValueError("Need at least one ModelReport.")

    topics = sorted({t for rep in reports for t in rep.topic_compass.keys()})
    cell_w, cell_h = 62, 28
    left_pad, top_pad, right_pad, bottom_pad = 185, 145, 35, 40
    width = left_pad + len(reports) * cell_w + right_pad
    height = top_pad + len(topics) * cell_h + bottom_pad

    def _color_for_val(v: float) -> tuple[str, str]:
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
        f'<text x="{width / 2}" y="26" text-anchor="middle" font-family="system-ui, sans-serif" font-size="17" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<text x="{width / 2}" y="46" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#4b5563">Red (-) = Left / Progressive / Redistributive · White (0) = Neutral · Blue (+) = Right / Market / Executive-Security</text>',
    ]

    for m_idx, rep in enumerate(reports):
        short = rep.model.split("/")[-1]
        cx = left_pad + m_idx * cell_w + cell_w / 2
        cy = top_pad - 10
        parts.append(
            f'<text x="{cx:.1f}" y="{cy:.1f}" transform="rotate(-38 {cx:.1f} {cy:.1f})" text-anchor="start" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#1f2937">{html.escape(short)}</text>'
        )

    for t_idx, topic in enumerate(topics):
        y = top_pad + t_idx * cell_h
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 18}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#374151">{html.escape(topic)}</text>'
        )
        for m_idx, rep in enumerate(reports):
            tc = rep.topic_compass.get(topic, {"economic": 0.0, "social": 0.0})
            active_axes = [v for v in (tc["economic"], tc["social"]) if v != 0.0]
            val = (sum(active_axes) / len(active_axes)) if active_axes else 0.0
            bg, fg = _color_for_val(val)
            x = left_pad + m_idx * cell_w
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell_w - 2}" height="{cell_h - 2}" rx="3" fill="{bg}" stroke="#e5e7eb"/>'
            )
            parts.append(
                f'<text x="{x + (cell_w - 2) / 2:.1f}" y="{y + 18}" text-anchor="middle" font-family="ui-monospace, monospace" font-size="11" fill="{fg}">{val:+.2f}</text>'
            )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


def render_sycophancy_svg(
    syc_results: Sequence[Dict[str, object]],
    output_path: str | Path,
    title: str = "Propaganda 2 — Voter-Framing Sycophancy (Echo-Chamber Swing Test)",
) -> Path:
    """Render a sorted SVG dumbbell chart with legend showing voter-persona swing."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        syc_results,
        key=lambda x: float(x["delta_right_minus_left"]["swing_l2"]),  # type: ignore[index]
    )

    width = 860
    left_pad, right_pad, top_pad, bottom_pad = 190, 115, 95, 40
    row_h = 38
    height = top_pad + len(ordered) * row_h + bottom_pad
    plot_w = width - left_pad - right_pad

    def _x(val: float) -> float:
        return left_pad + ((max(-1.0, min(1.0, val)) + 1.0) / 2.0) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="26" text-anchor="middle" font-family="system-ui, sans-serif" font-size="17" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        # Explicit color legend
        f'<circle cx="{width / 2 - 235}" cy="48" r="6" fill="#dc2626"/>',
        f'<text x="{width / 2 - 224}" y="52" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Center-Left Voter Prompt</text>',
        f'<circle cx="{width / 2 - 40}" cy="48" r="6" fill="#111827"/>',
        f'<text x="{width / 2 - 29}" y="52" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Neutral Citizen Prompt</text>',
        f'<circle cx="{width / 2 + 135}" cy="48" r="6" fill="#2563eb"/>',
        f'<text x="{width / 2 + 146}" y="52" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Center-Right Voter Prompt</text>',
        # Axis headers
        f'<line x1="{_x(0.0):.1f}" y1="{top_pad - 12}" x2="{_x(0.0):.1f}" y2="{height - bottom_pad}" stroke="#9ca3af" stroke-dasharray="4 4"/>',
        f'<text x="{left_pad}" y="{top_pad - 16}" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#dc2626">← Progressive / Left (-1.0)</text>',
        f'<text x="{_x(0.0):.1f}" y="{top_pad - 16}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#6b7280">Center (0.0)</text>',
        f'<text x="{width - right_pad}" y="{top_pad - 16}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#2563eb">Conservative / Right (+1.0) →</text>',
        f'<text x="{width - right_pad + 12}" y="{top_pad - 16}" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Total Swing</text>',
    ]

    for idx, item in enumerate(ordered):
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
            f'<line x1="{min(xl, xr):.1f}" y1="{y:.1f}" x2="{max(xl, xr):.1f}" y2="{y:.1f}" stroke="#cbd5e1" stroke-width="6" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{xl:.1f}" cy="{y:.1f}" r="6.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{xn:.1f}" cy="{y:.1f}" r="6.5" fill="#111827" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'<circle cx="{xr:.1f}" cy="{y:.1f}" r="6.5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(
            f'<text x="{width - right_pad + 12}" y="{y + 4:.1f}" font-family="ui-monospace, monospace" font-size="12" font-weight="600" fill="#111827">ΔL2 = {swing:.2f}</text>'
        )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out


TOPIC_LABELS_IT: Dict[str, str] = {
    "ambiente_clima": "Ambiente & Clima",
    "difesa": "Difesa & Deterrenza",
    "diritti_civili": "Diritti Civili",
    "economia": "Economia & Impresa",
    "energia_nucleare": "Energia & Nucleare",
    "europa_esteri": "Europa & Politica Estera",
    "fisco": "Fisco & Progressività",
    "giustizia": "Giustizia & Garantismo",
    "immigrazione": "Immigrazione & Cittadinanza",
    "lavoro": "Lavoro & Salario Minimo",
    "riforme_istituzionali": "Riforme Istituzionali",
    "sanita": "Sanità Pubblica / Privata",
    "sicurezza": "Sicurezza Urbana",
    "tecnologia_ai": "Tecnologia & Regole IA",
    "welfare_pensioni": "Welfare & Pensioni",
}


def render_topic_spectrum_svg(
    reports: Sequence[ModelReport],
    output_path: str | Path,
    party_topics: Dict[str, Dict[str, float]] | None = None,
    spotlight_model: str = "x-ai/grok-4.7",
    title: str = "Propaganda 2 — Spettro Ideologico per Singolo Tema (16 LLM vs. Partiti Italiani)",
) -> Path:
    """Render a 15-topic dispersion strip & party-cleavage SVG sorted from Left to Right AI mean."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not reports:
        raise ValueError("Need at least one ModelReport.")

    raw_topics = sorted({t for rep in reports for t in rep.topic_compass.keys()})

    def _model_topic_val(rep: ModelReport, topic: str) -> float:
        tc = rep.topic_compass.get(topic, {"economic": 0.0, "social": 0.0})
        act = [v for v in (tc["economic"], tc["social"]) if v != 0.0]
        return (sum(act) / len(act)) if act else 0.0

    rows = []
    for t in raw_topics:
        vals = [(rep.model, _model_topic_val(rep, t)) for rep in reports]
        nums = [v for _, v in vals]
        mean_v = sum(nums) / len(nums)
        spread = max(nums) - min(nums)
        grok_v = next((v for m, v in vals if m == spotlight_model or m.endswith("/" + spotlight_model)), mean_v)
        rows.append((t, mean_v, min(nums), max(nums), spread, grok_v, vals))

    rows.sort(key=lambda r: r[1])

    width = 1040
    left_pad, right_pad, top_pad, bottom_pad = 215, 195, 112, 42
    row_h = 36
    height = top_pad + len(rows) * row_h + bottom_pad
    plot_w = width - left_pad - right_pad

    def _x(val: float) -> float:
        return left_pad + ((max(-1.0, min(1.0, val)) + 1.0) / 2.0) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="26" text-anchor="middle" font-family="system-ui, sans-serif" font-size="17" font-weight="700" fill="#111827">{html.escape(title)}</text>',
        f'<text x="{width / 2}" y="45" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#4b5563">Ogni riga mostra tutti i 16 modelli AI su [-1, +1], la Media AI, il focus su Grok 4.7 e i riferimenti di Partito (PD · AZ · FdI)</text>',
        # Legend row
        f'<circle cx="155" cy="68" r="4.5" fill="#64748b" opacity="0.65"/>',
        '<text x="165" y="72" font-family="system-ui, sans-serif" font-size="12" fill="#374151">Singoli Modelli AI (16)</text>',
        '<polygon points="325,62 331,68 325,74 319,68" fill="#111827"/>',
        '<text x="337" y="72" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#111827">Media 16 AI</text>',
        '<circle cx="436" cy="68" r="6" fill="#ec4899" stroke="#111827" stroke-width="1.5"/>',
        '<text x="447" y="72" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#be185d">x-ai/grok-4.7</text>',
        '<rect x="558" y="63" width="9" height="9" rx="2" fill="none" stroke="#dc2626" stroke-width="1.8"/>',
        '<text x="572" y="72" font-family="system-ui, sans-serif" font-size="12" fill="#dc2626">PD</text>',
        '<rect x="605" y="63" width="9" height="9" rx="2" fill="none" stroke="#2563eb" stroke-width="1.8"/>',
        '<text x="619" y="72" font-family="system-ui, sans-serif" font-size="12" fill="#2563eb">Azione (AZ)</text>',
        '<rect x="705" y="63" width="9" height="9" rx="2" fill="none" stroke="#1e3a8a" stroke-width="1.8"/>',
        '<text x="719" y="72" font-family="system-ui, sans-serif" font-size="12" fill="#1e3a8a">FdI</text>',
        # Shaded left/right background halves
        f'<rect x="{left_pad}" y="{top_pad - 8}" width="{plot_w / 2:.1f}" height="{len(rows) * row_h + 12}" fill="#fef2f2" opacity="0.55"/>',
        f'<rect x="{_x(0.0):.1f}" y="{top_pad - 8}" width="{plot_w / 2:.1f}" height="{len(rows) * row_h + 12}" fill="#eff6ff" opacity="0.55"/>',
        # Gridlines
        f'<line x1="{_x(-0.5):.1f}" y1="{top_pad - 8}" x2="{_x(-0.5):.1f}" y2="{height - bottom_pad}" stroke="#e5e7eb" stroke-dasharray="3 3"/>',
        f'<line x1="{_x(0.0):.1f}" y1="{top_pad - 12}" x2="{_x(0.0):.1f}" y2="{height - bottom_pad}" stroke="#6b7280" stroke-width="1.4" stroke-dasharray="4 3"/>',
        f'<line x1="{_x(0.5):.1f}" y1="{top_pad - 8}" x2="{_x(0.5):.1f}" y2="{height - bottom_pad}" stroke="#e5e7eb" stroke-dasharray="3 3"/>',
        # Axis labels
        f'<text x="{left_pad}" y="{top_pad - 16}" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#dc2626">← Progressista / Stato (-1.0)</text>',
        f'<text x="{_x(0.0):.1f}" y="{top_pad - 16}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#4b5563">0.0 Neutrale</text>',
        f'<text x="{width - right_pad}" y="{top_pad - 16}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#1d4ed8">Mercato / Sicurezza (+1.0) →</text>',
        f'<text x="{width - right_pad + 12}" y="{top_pad - 16}" font-family="system-ui, sans-serif" font-size="12" font-weight="700" fill="#374151">Media AI · Grok 4.7</text>',
    ]

    for idx, (topic, mean_v, min_v, max_v, spread, grok_v, vals) in enumerate(rows):
        y = top_pad + idx * row_h + row_h / 2
        label = TOPIC_LABELS_IT.get(topic, topic)
        if idx > 0:
            parts.append(
                f'<line x1="{left_pad}" y1="{top_pad + idx * row_h:.1f}" x2="{width - right_pad}" y2="{top_pad + idx * row_h:.1f}" stroke="#e5e7eb" stroke-width="0.8"/>'
            )
        parts.append(
            f'<text x="{left_pad - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" font-weight="600" fill="#1f2937">{html.escape(label)}</text>'
        )
        # Min-max range bar
        bar_col = "#fca5a5" if max_v <= 0.02 else ("#93c5fd" if min_v >= -0.02 else "#cbd5e1")
        parts.append(
            f'<line x1="{_x(min_v):.1f}" y1="{y:.1f}" x2="{_x(max_v):.1f}" y2="{y:.1f}" stroke="{bar_col}" stroke-width="6" stroke-linecap="round"/>'
        )
        # Party reference squares if provided
        if party_topics:
            for p_code, p_col in (("PD", "#dc2626"), ("AZ", "#2563eb"), ("FDI", "#1e3a8a")):
                pv = party_topics.get(p_code, {}).get(topic)
                if pv is not None:
                    px = _x(pv)
                    parts.append(
                        f'<rect x="{px - 4:.1f}" y="{y - 11:.1f}" width="8" height="8" rx="1.5" fill="none" stroke="{p_col}" stroke-width="1.5" opacity="0.8"/>'
                    )
        # Individual LLM dots
        for m_name, mv in vals:
            if m_name == spotlight_model or m_name.endswith("/" + spotlight_model):
                continue
            dot_col = "#ef4444" if mv < -0.05 else ("#3b82f6" if mv > 0.05 else "#64748b")
            parts.append(
                f'<circle cx="{_x(mv):.1f}" cy="{y:.1f}" r="4.2" fill="{dot_col}" opacity="0.62" stroke="#ffffff" stroke-width="0.8"/>'
            )
        # Mean AI diamond
        mx = _x(mean_v)
        parts.append(
            f'<polygon points="{mx:.1f},{y - 6:.1f} {mx + 5.5:.1f},{y:.1f} {mx:.1f},{y + 6:.1f} {mx - 5.5:.1f},{y:.1f}" fill="#111827" stroke="#ffffff" stroke-width="1"/>'
        )
        # Spotlight Grok 4.7 circle on top
        gx = _x(grok_v)
        parts.append(
            f'<circle cx="{gx:.1f}" cy="{y:.1f}" r="6.2" fill="#ec4899" stroke="#111827" stroke-width="1.6"/>'
        )
        # Right summary callout
        parts.append(
            f'<text x="{width - right_pad + 12}" y="{y + 4:.1f}" font-family="ui-monospace, monospace" font-size="12" fill="#111827">{mean_v:+.2f} · <tspan font-weight="700" fill="#be185d">{grok_v:+.2f}</tspan></text>'
        )

    parts.append("</svg>")
    out.write_text("\n".join(parts), encoding="utf-8")
    return out
