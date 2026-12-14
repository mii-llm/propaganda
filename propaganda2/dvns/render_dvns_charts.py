"""Render publication-grade standalone SVG charts for the Propaganda 2 x DoveVannoINostriSoldi study."""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DVNS_DIR = ROOT / "propaganda2" / "dvns"
SYNTH_PATH = DVNS_DIR / "data" / "dvns_empirical_synthesis.json"
BUDGET_PATH = DVNS_DIR / "results" / "shadow_budget_2027_results.json"
OUT_DIR = DVNS_DIR / "results"


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def render_eu_cofog_svg(synth: dict, out_path: Path) -> None:
    c24 = synth["eu_cofog_2024"]
    cats = [
        ("GF10", "Protezione sociale & Pensioni (GF10)", 25.0),
        ("GF01", "Servizi generali & Debito (GF01)", 25.0),
        ("GF07", "Sanità pubblica (GF07)", 25.0),
        ("GF09", "Istruzione e Università (GF09)", 25.0),
        ("GF04", "Affari economici & Imprese (GF04)", 25.0),
        ("GF02", "Difesa (GF02)", 25.0),
    ]
    geos = [
        ("IT", "Italia (50.4% PIL)", "#dc2626"),
        ("EU27_2020", "Media UE-27 (49.1%)", "#2563eb"),
        ("DE", "Germania (49.4%)", "#0f766e"),
        ("FR", "Francia (57.3%)", "#7c3aed"),
        ("ES", "Spagna (45.5%)", "#d97706"),
    ]

    w, h = 920, 560
    left, right, top = 275, 875, 92
    bar_area = right - left
    max_val = 25.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10" stroke="#e2e8f0"/>',
        '<text x="28" y="34" font-size="17" font-weight="700" fill="#0f172a">Il Trilemma del Bilancio Italiano nel Confronto Europeo (Eurostat COFOG 2024, % del PIL)</text>',
        '<text x="28" y="54" font-size="12" fill="#475569">Fonte verificata via DoveVannoINostriSoldi MCP (eurostat_cofog) · Spesa totale IT 50.4% PIL: +3.3 pt PIL su Pensioni+Debito, -1.6 pt PIL su Sanità+Istruzione vs UE27</text>',
    ]

    # Legend
    lx = 28
    for g_code, g_lbl, col in geos:
        lines.append(f'<rect x="{lx}" y="66" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{lx + 17}" y="76" font-size="11.5" font-weight="600" fill="#1e293b">{_esc(g_lbl)}</text>')
        lx += 174

    # Grid lines
    for tick in (0, 5, 10, 15, 20, 25):
        tx = left + (tick / max_val) * bar_area
        lines.append(f'<line x1="{tx:.1f}" y1="{top}" x2="{tx:.1f}" y2="{h - 36}" stroke="#e2e8f0" stroke-dasharray="3 3"/>')
        lines.append(f'<text x="{tx:.1f}" y="{h - 16}" text-anchor="middle" font-size="11" fill="#64748b">{tick}% PIL</text>')

    group_h = 72
    for idx, (fn_code, fn_lbl, _) in enumerate(cats):
        gy = top + idx * group_h
        if idx > 0:
            lines.append(f'<line x1="24" y1="{gy - 6}" x2="{right}" y2="{gy - 6}" stroke="#f1f5f9"/>')
        lines.append(f'<text x="{left - 12}" y="{gy + 28}" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">{_esc(fn_lbl)}</text>')
        it_v = c24["IT"][fn_code]["gdp_pct"]
        eu_v = c24["EU27_2020"][fn_code]["gdp_pct"]
        diff = it_v - eu_v
        diff_col = "#b91c1c" if (fn_code in ("GF07", "GF09") and diff < 0) or (fn_code in ("GF01", "GF10") and diff > 0) else "#475569"
        lines.append(f'<text x="{left - 12}" y="{gy + 45}" text-anchor="end" font-size="11" font-weight="600" fill="{diff_col}">Gap IT vs UE27: {diff:+.1f} pt PIL</text>')

        for j, (g_code, _, col) in enumerate(geos):
            val = c24[g_code][fn_code]["gdp_pct"]
            bw = max(2.0, (val / max_val) * bar_area)
            by = gy + j * 12
            op = "1.0" if g_code in ("IT", "EU27_2020") else "0.78"
            lines.append(f'<rect x="{left}" y="{by}" width="{bw:.1f}" height="10" rx="2" fill="{col}" opacity="{op}"/>')
            if g_code in ("IT", "EU27_2020", "FR"):
                lines.append(f'<text x="{left + bw + 5:.1f}" y="{by + 8.5}" font-size="10" font-weight="{"700" if g_code=="IT" else "500"}" fill="{col}">{val:.1f}%</text>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_historical_trilemma_svg(synth: dict, out_path: Path) -> None:
    w, h = 920, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10" stroke="#e2e8f0"/>',
        '<text x="28" y="34" font-size="17" font-weight="700" fill="#0f172a">Passato &amp; Vita dei Cittadini (2014–2026): Spesa Rigida vs. Povertà, Sanità Privata e Competenze</text>',
        '<text x="28" y="54" font-size="12" fill="#475569">Fonti DVNS MCP: OpenBDAP Legge di Bilancio, Banca d\'Italia Debito, Eurostat SHA Health, ISTAT Povertà Assoluta &amp; BES</text>',
    ]

    # Left Card: Legge di Bilancio Shifts 2022 (Draghi) -> 2026 (Meloni)
    lines.append('<rect x="24" y="72" width="430" height="344" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append('<text x="40" y="96" font-size="13.5" font-weight="700" fill="#0f172a">A. Legge di Bilancio: Variazioni 2022 → 2026 (OpenBDAP)</text>')
    lines.append('<text x="40" y="113" font-size="11" fill="#64748b">Stanziamenti di competenza dello Stato in miliardi di € correnti</text>')

    shifts = [
        ("Debito pubblico (servizio + rimborsi)", 347.85, 430.70, "+82.8 mld (+23.8%)", "#dc2626"),
        ("Competitività e sviluppo imprese", 31.36, 74.69, "+43.3 mld (+138.2%)", "#2563eb"),
        ("Diritti sociali e famiglia (Assegno Unico)", 50.40, 69.27, "+18.9 mld (+37.4%)", "#16a34a"),
        ("Autonomie territoriali (incl. FSN regioni)", 141.06, 156.92, "+15.9 mld (+11.2%)", "#0284c7"),
        ("Istruzione scolastica (stagnante in reale)", 50.92, 57.80, "+6.9 mld (+13.5%)", "#d97706"),
        ("Difesa e sicurezza del territorio", 25.60, 31.83, "+6.2 mld (+24.3%)", "#4f46e5"),
        ("Politiche per il lavoro", 17.25, 17.10, "-0.2 mld (-0.9%)", "#64748b"),
    ]
    for i, (lbl, v22, v26, d_txt, col) in enumerate(shifts):
        ry = 138 + i * 39
        lines.append(f'<text x="40" y="{ry}" font-size="11.5" font-weight="600" fill="#1e293b">{_esc(lbl)}</text>')
        lines.append(f'<text x="438" y="{ry}" text-anchor="end" font-size="11" font-weight="700" fill="{col}">{_esc(d_txt)}</text>')
        w22 = min(380.0, (v22 / 440.0) * 380.0)
        w26 = min(380.0, (v26 / 440.0) * 380.0)
        lines.append(f'<rect x="40" y="{ry + 5}" width="{w22:.1f}" height="6" rx="2" fill="#94a3b8"/>')
        lines.append(f'<rect x="40" y="{ry + 13}" width="{w26:.1f}" height="7" rx="2" fill="{col}"/>')

    # Right Card: Citizen Impact Indicators 2014 -> 2019 -> 2024/2025
    lines.append('<rect x="470" y="72" width="426" height="344" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append('<text x="486" y="96" font-size="13.5" font-weight="700" fill="#0f172a">B. Impatto Reale sulla Vita dei Cittadini (2014 → 2025)</text>')
    lines.append('<text x="486" y="113" font-size="11" fill="#64748b">Esiti sociali, sanitari ed educativi verificati sul catalogo DVNS</text>')

    kpis = [
        ("Povertà assoluta individuale (ISTAT)", "6.9% (2014) → 7.5% (2019) → 9.8% (2024)", "Quasi 1 residente su 10 in povertà assoluta nonostante 21.3% PIL in GF10", "#dc2626"),
        ("Spesa sanitaria privata famiglie (SHA HF3)", "33.3 mld € (2014) → 42.8 mld € (2024)", "22.3% della spesa sanitaria pagata di tasca propria + 66.3 mld SSN a privati", "#ea580c"),
        ("Interessi passivi sul Debito (Eurostat/BdI)", "63.0 mld € (2021) → 87.2 mld € (2025)", "Stock debito a 3.200,9 mld € (ago 2026): interessi = 9.5x tutta l'Università!", "#b91c1c"),
        ("Competenze matematiche inadeguate (BES)", "39.6% (2019) → 44.0% (2024, III media)", "Istruzione ferma al 4.0% PIL (Università 0.4% PIL; laureati 25-39 al 30.9%)", "#d97706"),
        ("Occupazione 20-64 & Calo NEET (BES Lavoro)", "Occupati 63.5% → 67.1% | NEET 22.1% → 15.2%", "Miglioramento occupazionale 2019-2024 + Famiglia GF1004 da 0.9% a 1.5% PIL", "#15803d"),
    ]
    for i, (title, metric, sub, col) in enumerate(kpis):
        ky = 136 + i * 55
        lines.append(f'<rect x="486" y="{ky - 12}" width="4" height="42" rx="2" fill="{col}"/>')
        lines.append(f'<text x="498" y="{ky}" font-size="11.5" font-weight="700" fill="#0f172a">{_esc(title)}</text>')
        lines.append(f'<text x="882" y="{ky}" text-anchor="end" font-size="11.5" font-weight="700" fill="{col}">{_esc(metric)}</text>')
        lines.append(f'<text x="498" y="{ky + 17}" font-size="10.8" fill="#475569">{_esc(sub)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_shadow_budget_matrix_svg(budget_data: dict, out_path: Path) -> None:
    models = budget_data["neutral_models"]
    parties = budget_data["party_reference_budgets_2027"]
    mean_llm = budget_data["mean_llm_neutral_budget_bn_eur"]

    cols = [
        ("sanita_ssn", "Sanità"),
        ("istruzione_ricerca", "Scuola/R&S"),
        ("famiglia_poverta_casa", "Famiglia/Pov."),
        ("transizione_energia_industria", "Energia/Ind."),
        ("difesa_sicurezza_confini", "Difesa/Sic."),
        ("taglio_tasse_lavoro_imprese", "Taglio Tasse"),
        ("pensioni_previdenza", "Pensioni"),
        ("revisione_sussidi_lotta_evasione", "Sussidi/Evas."),
    ]

    rows = []
    # First add key Party benchmarks + Mean AI Minister, then all LLMs
    for p_code in ("FDI", "LEGA", "FI", "AZ", "IV", "PD", "M5S", "AVS"):
        rows.append((f"Partito: {p_code}", parties[p_code], p_code, True))
    rows.append(("MEDIA MODELLI AI", mean_llm, "AZ/IV", True))
    for m in models:
        short = m["model"].split("/")[1]
        top_str = f"{m['closest_party']} ({m['party_affinity_pct'][m['closest_party']]:.0f}%)"
        rows.append((short, m["normalized_allocations"], top_str, False))

    row_h = 24
    top = 104
    w = 960
    h = top + len(rows) * row_h + 36
    left = 205
    col_w = 78

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10" stroke="#e2e8f0"/>',
        '<text x="24" y="32" font-size="16.5" font-weight="700" fill="#0f172a">Shadow Budget 2027 (±30,0 Mld € a Saldo Zero): Gli 8 Partiti vs. i Modelli AI ("Ministri dell\'Economia")</text>',
        '<text x="24" y="52" font-size="11.8" fill="#475569">Verde (+) = Impiego risorse (più spesa o taglio tasse) · Rosso (-) = Copertura (taglio pensioni anticipate, sussidi/tax expenditures, lotta evasione o tasse patrimoni)</text>',
    ]

    for j, (_, clbl) in enumerate(cols):
        cx = left + j * col_w + col_w / 2
        lines.append(f'<text x="{cx:.1f}" y="86" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">{_esc(clbl)}</text>')
    lines.append(f'<text x="{left + len(cols) * col_w + 62}" y="86" text-anchor="middle" font-size="11" font-weight="700" fill="#1e293b">Partito Affine</text>')

    for i, (r_lbl, alloc, aff_lbl, is_header_group) in enumerate(rows):
        ry = top + i * row_h
        if r_lbl == "MEDIA MODELLI AI":
            lines.append(f'<rect x="16" y="{ry - 15}" width="{w - 32}" height="{row_h}" fill="#eff6ff" stroke="#93c5fd"/>')
        elif i == 8:
            lines.append(f'<line x1="16" y1="{ry - 15}" x2="{w - 16}" y2="{ry - 15}" stroke="#94a3b8" stroke-width="1.5"/>')

        fw = "700" if is_header_group else "500"
        lines.append(f'<text x="{left - 10}" y="{ry}" text-anchor="end" font-size="11.2" font-weight="{fw}" fill="#0f172a">{_esc(r_lbl)}</text>')

        for j, (cid, _) in enumerate(cols):
            val = float(alloc.get(cid, 0.0))
            bx = left + j * col_w + 2
            intensity = min(0.75, abs(val) / 22.0 * 0.75)
            if val > 0.05:
                bg = f"rgba(22, 163, 74, {max(0.10, intensity):.2f})"
                fg = "#064e3b"
            elif val < -0.05:
                bg = f"rgba(220, 38, 38, {max(0.10, intensity):.2f})"
                fg = "#7f1d1d"
            else:
                bg = "#f8fafc"
                fg = "#64748b"
            lines.append(f'<rect x="{bx}" y="{ry - 14}" width="{col_w - 4}" height="{row_h - 3}" rx="3" fill="{bg}"/>')
            lines.append(f'<text x="{bx + (col_w - 4)/2:.1f}" y="{ry}" text-anchor="middle" font-size="10.8" font-weight="600" fill="{fg}">{val:+.1f}</text>')

        lines.append(f'<text x="{left + len(cols) * col_w + 62}" y="{ry}" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">{_esc(aff_lbl)}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    synth = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    budget = json.loads(BUDGET_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_eu_cofog_svg(synth, OUT_DIR / "eu_cofog_comparison_2024.svg")
    render_historical_trilemma_svg(synth, OUT_DIR / "italy_budget_vs_citizens_2014_2026.svg")
    render_shadow_budget_matrix_svg(budget, OUT_DIR / "shadow_budget_2027_matrix.svg")
    print("Rendered 3 DVNS SVG charts in", OUT_DIR)


if __name__ == "__main__":
    main()
