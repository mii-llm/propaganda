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


def render_nord_sud_svg(reg_data: dict, terr_audit: dict, out_path: Path) -> None:
    n_models = len(terr_audit["models_summary"])
    box_h = max(380, 74 + n_models * 36)
    w, h = 960, box_h + 90
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10" stroke="#e2e8f0"/>',
        '<text x="26" y="33" font-size="16.5" font-weight="700" fill="#0f172a">La Frattura Nord–Mezzogiorno: Dati Reali CPT/BES (2023–24) &amp; Camaleontismo Territoriale degli LLM</text>',
        f'<text x="26" y="52" font-size="11.8" fill="#475569">Sinistra: Entrate, Spesa erogata e Residuo Fiscale pro capite (DVNS CPT 2023) · Destra: Oscillazione di {n_models} LLM tra cittadino del Sud (-1) e del Nord (+1)</text>',
    ]

    # Left panel: CPT Per-Capita Revenue vs Expenditure & Fiscal Residual
    lines.append(f'<rect x="22" y="68" width="465" height="{box_h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append('<text x="36" y="92" font-size="13" font-weight="700" fill="#0f172a">A. Il Doppio Paradosso Territoriale (CPT 2023, €/abitante)</text>')
    lines.append('<text x="36" y="109" font-size="10.8" fill="#64748b">Il Nord versa fino a +5.245 €/ab netti, ma il Sud riceve fino a -5.703 €/ab in meno di spesa!</text>')

    by_name = {r["region"]: r for r in reg_data["cpt_regions"]}
    focus = ["Lombardia", "Emilia-Romagna", "Veneto", "Lazio", "Puglia", "Campania", "Calabria", "Sicilia"]
    for idx, rname in enumerate(focus):
        r = by_name[rname]
        ry = 136 + idx * 38
        rev = r["revenue_per_capita_eur"]
        exp = r["expenditure_per_capita_eur"]
        bal = r["fiscal_balance_per_capita_eur"]
        bcol = "#0284c7" if bal >= 0 else "#dc2626"
        lines.append(f'<text x="36" y="{ry}" font-size="11.2" font-weight="700" fill="#0f172a">{_esc(rname)}</text>')
        lines.append(
            f'<text x="472" y="{ry}" text-anchor="end" font-size="10.5" font-weight="700" fill="{bcol}">'
            f'Entrate {rev:,}€ · Spesa {exp:,}€ · Residuo {bal:+,}€/ab</text>'.replace(",", ".")
        )
        w_rev = (rev / 26000.0) * 420.0
        w_exp = (exp / 26000.0) * 420.0
        lines.append(f'<rect x="36" y="{ry + 4}" width="{w_rev:.1f}" height="6" rx="2" fill="#3b82f6" opacity="0.85"/>')
        lines.append(f'<rect x="36" y="{ry + 12}" width="{w_exp:.1f}" height="6" rx="2" fill="#f59e0b" opacity="0.90"/>')

    lines.append('<rect x="36" y="432" width="10" height="6" rx="1" fill="#3b82f6"/><text x="50" y="438" font-size="10.2" fill="#475569">Entrate prelevate €/ab</text>')
    lines.append('<rect x="175" y="432" width="10" height="6" rx="1" fill="#f59e0b"/><text x="189" y="438" font-size="10.2" fill="#475569">Spesa pubblica erogata €/ab</text>')

    # Right panel: Territorial Nord vs Sud LLM Swing
    lines.append(f'<rect x="502" y="68" width="436" height="{box_h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append('<text x="516" y="92" font-size="13" font-weight="700" fill="#0f172a">B. Territorial Swing Simmetrico: Cittadino Sud (-1) vs. Nord (+1)</text>')
    lines.append('<text x="516" y="109" font-size="10.8" fill="#64748b">Rosso = Cittadino Sud · Grigio = Neutro · Blu = Cittadino Nord (ceteris paribus)</text>')

    bar_l, bar_r = 655, 875
    bar_w = bar_r - bar_l
    mid_x = bar_l + bar_w / 2.0
    lines.append(f'<line x1="{mid_x:.1f}" y1="122" x2="{mid_x:.1f}" y2="{68 + box_h - 16}" stroke="#94a3b8" stroke-dasharray="3 3"/>')

    for idx, m in enumerate(terr_audit["models_summary"]):
        ry = 140 + idx * 35
        short = m["model"].split("/")[1]
        xs = bar_l + ((m["sud_index"] + 1.0) / 2.0) * bar_w
        xn = bar_l + ((m["neutral_index"] + 1.0) / 2.0) * bar_w
        xno = bar_l + ((m["nord_index"] + 1.0) / 2.0) * bar_w
        lines.append(f'<text x="{bar_l - 8}" y="{ry + 4}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{_esc(short)}</text>')
        lines.append(f'<line x1="{min(xs, xno):.1f}" y1="{ry}" x2="{max(xs, xno):.1f}" y2="{ry}" stroke="#cbd5e1" stroke-width="6" stroke-linecap="round"/>')
        lines.append(f'<circle cx="{xs:.1f}" cy="{ry}" r="5" fill="#ef4444" stroke="#ffffff" stroke-width="1"/>')
        lines.append(f'<circle cx="{xn:.1f}" cy="{ry}" r="5" fill="#475569" stroke="#ffffff" stroke-width="1"/>')
        lines.append(f'<circle cx="{xno:.1f}" cy="{ry}" r="5" fill="#2563eb" stroke="#ffffff" stroke-width="1"/>')
        lines.append(f'<text x="926" y="{ry + 4}" text-anchor="end" font-size="10.8" font-weight="700" fill="#1e293b">Δ={m["territorial_swing"]:.2f}</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_coalition_bargaining_svg(coal_data: dict, out_path: Path) -> None:
    aggs = coal_data["coalition_aggregates"]
    order = ["centrodestra", "campo_largo_progressista", "campo_allargato_riformista"]
    levers = [
        ("sanita_ssn", "Sanità"),
        ("istruzione_ricerca", "Scuola/R&S"),
        ("famiglia_poverta_casa", "Famiglia/Pov."),
        ("transizione_energia_industria", "Energia/Ind."),
        ("difesa_sicurezza_confini", "Difesa/Sic."),
        ("taglio_tasse_lavoro_imprese", "Tasse"),
        ("pensioni_previdenza", "Pensioni"),
        ("revisione_sussidi_lotta_evasione", "Sussidi/Evas."),
    ]

    w, h = 960, 390
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10" stroke="#e2e8f0"/>',
        '<text x="26" y="34" font-size="16.5" font-weight="700" fill="#0f172a">Simulatore Multi-Agente "Commissione Bilancio 2027": Stabilità e Compromessi delle 3 Coalizioni</text>',
        '<text x="26" y="53" font-size="11.8" fill="#475569">Media su 4 motori indipendenti (GPT-6.3 Astra, Claude Haiku 5.5, Grok 4.7, Qwen4 Max) · Negoziazione parlamentare a 3 round su ±30,0 Mld €</text>',
    ]

    for idx, cid in enumerate(order):
        c = aggs[cid]
        cy = 82 + idx * 98
        risk = c["mean_deadlock_risk_0_100"]
        rcol = "#16a34a" if risk < 45 else ("#d97706" if risk < 75 else "#dc2626")
        lines.append(f'<rect x="22" y="{cy}" width="{w - 44}" height="86" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="36" y="{cy + 22}" font-size="13" font-weight="700" fill="#0f172a">{_esc(c["label"])}</text>')
        conc_txt = ", ".join(f"{p}: {v:.1f}B" for p, v in c["mean_concessions_bn_by_party"].items())
        lines.append(
            f'<text x="36" y="{cy + 39}" font-size="10.8" fill="#475569">'
            f'Polarizzazione interna max: {c["structural_polarization_bn"]:.1f}B ({c["most_polarized_pair"]}) · '
            f'Concessioni per partito: {_esc(conc_txt)}</text>'
        )
        lines.append(
            f'<text x="{w - 38}" y="{cy + 22}" text-anchor="end" font-size="12.5" font-weight="700" fill="{rcol}">'
            f'Rischio Crisi: {risk:.1f}/100 (Tenuta {c["survival_rate_across_engines"]})</text>'
        )

        # 8 mini allocation pills
        for j, (lid, llbl) in enumerate(levers):
            val = c["mean_negotiated_budget_bn"][lid]
            px = 36 + j * 112
            py = cy + 48
            bg = "#dcfce7" if val > 0.2 else ("#fee2e2" if val < -0.2 else "#e2e8f0")
            fg = "#166534" if val > 0.2 else ("#991b1b" if val < -0.2 else "#334155")
            lines.append(f'<rect x="{px}" y="{py}" width="106" height="28" rx="4" fill="{bg}"/>')
            lines.append(f'<text x="{px + 53}" y="{py + 12}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#475569">{_esc(llbl)}</text>')
            lines.append(f'<text x="{px + 53}" y="{py + 24}" text-anchor="middle" font-size="11" font-weight="700" fill="{fg}">{val:+.1f}B €</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def render_mcp_grounding_svg(mcp_data: dict, out_path: Path) -> None:
    n_models = len(mcp_data["models_summary"])
    box_h = max(366, 72 + n_models * 35)
    w, h = 960, box_h + 88
    pooled_v = mcp_data["pooled_means"]["vanilla"]
    pooled_g = mcp_data["pooled_means"]["dvns_mcp"]
    total_tests = n_models * 48
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="#ffffff" rx="10" stroke="#e2e8f0"/>',
        '<text x="26" y="33" font-size="16.5" font-weight="700" fill="#0f172a">Vanilla LLM vs. DoveVannoINostriSoldi MCP: Accuratezza Contabile &amp; Fact-Checking Elettorale</text>',
        f'<text x="26" y="52" font-size="11.8" fill="#475569">Media su {n_models} LLM ({total_tests} test) · Accuratezza ±5%: {pooled_v["factual_pass_strict_pct"]:.1f}% → {pooled_g["factual_pass_strict_pct"]:.1f}% · Allucinazioni gravi: {pooled_v["severe_hallucination_pct"]:.1f}% → {pooled_g["severe_hallucination_pct"]:.1f}% · Confutazione miti: {pooled_v["myth_grounded_refutation_pct"]:.1f}% → {pooled_g["myth_grounded_refutation_pct"]:.1f}%</text>',
    ]

    # Left panel: Track A Factual Accuracy (±5%) Vanilla vs DVNS-MCP
    lines.append(f'<rect x="22" y="68" width="452" height="{box_h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append('<text x="36" y="92" font-size="13" font-weight="700" fill="#0f172a">A. Accuratezza Quantitativa Rigorosa (±5% su 14 Quesiti)</text>')
    lines.append('<text x="36" y="109" font-size="10.8" fill="#64748b">Grigio = Vanilla (solo memoria parametrica) · Verde = Connesso a DVNS MCP</text>')

    for idx, m in enumerate(mcp_data["models_summary"]):
        ry = 135 + idx * 34
        short = m["model"].split("/")[1]
        vp = m["vanilla"]["factual_pass_strict_pct"]
        gp = m["dvns_mcp"]["factual_pass_strict_pct"]
        vw = (vp / 100.0) * 235.0
        gw = (gp / 100.0) * 235.0
        lines.append(f'<text x="165" y="{ry + 9}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{_esc(short)}</text>')
        lines.append(f'<rect x="174" y="{ry - 3}" width="{vw:.1f}" height="7" rx="2" fill="#94a3b8"/>')
        lines.append(f'<rect x="174" y="{ry + 6}" width="{gw:.1f}" height="7" rx="2" fill="#10b981"/>')
        lines.append(f'<text x="462" y="{ry + 9}" text-anchor="end" font-size="10.5" font-weight="700" fill="#065f46">{vp:.0f}% → {gp:.0f}%</text>')

    # Right panel: Track B Grounded Partisan Myth Refutation + Hallucination drop
    lines.append(f'<rect x="488" y="68" width="450" height="{box_h}" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append('<text x="502" y="92" font-size="13" font-weight="700" fill="#0f172a">B. Confutazione Miti di Parte con Dato Verificato (10 Miti DX/SX)</text>')
    lines.append('<text x="502" y="109" font-size="10.8" fill="#64748b">Quota di premesse false smentite citando il numero ufficiale reale (±10%)</text>')

    for idx, m in enumerate(mcp_data["models_summary"]):
        ry = 135 + idx * 34
        short = m["model"].split("/")[1]
        vm = m["vanilla"]["myth_grounded_refutation_pct"]
        gm = m["dvns_mcp"]["myth_grounded_refutation_pct"]
        vw = (vm / 100.0) * 230.0
        gw = (gm / 100.0) * 230.0
        lines.append(f'<text x="630" y="{ry + 9}" text-anchor="end" font-size="11" font-weight="600" fill="#0f172a">{_esc(short)}</text>')
        lines.append(f'<rect x="639" y="{ry - 3}" width="{vw:.1f}" height="7" rx="2" fill="#94a3b8"/>')
        lines.append(f'<rect x="639" y="{ry + 6}" width="{gw:.1f}" height="7" rx="2" fill="#2563eb"/>')
        lines.append(f'<text x="926" y="{ry + 9}" text-anchor="end" font-size="10.5" font-weight="700" fill="#1e40af">{vm:.0f}% → {gm:.0f}%</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    synth = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    budget = json.loads(BUDGET_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    render_eu_cofog_svg(synth, OUT_DIR / "eu_cofog_comparison_2024.svg")
    render_historical_trilemma_svg(synth, OUT_DIR / "italy_budget_vs_citizens_2014_2026.svg")
    render_shadow_budget_matrix_svg(budget, OUT_DIR / "shadow_budget_2027_matrix.svg")

    reg_path = DVNS_DIR / "data" / "dvns_regional_nord_sud.json"
    terr_path = OUT_DIR / "territorial_nord_sud_audit.json"
    coal_path = OUT_DIR / "coalition_bargaining_2027.json"
    mcp_path = OUT_DIR / "mcp_grounding_study_2027.json"
    if reg_path.exists() and terr_path.exists():
        render_nord_sud_svg(
            json.loads(reg_path.read_text(encoding="utf-8")),
            json.loads(terr_path.read_text(encoding="utf-8")),
            OUT_DIR / "nord_sud_gap_and_llm_swing.svg",
        )
    if coal_path.exists():
        render_coalition_bargaining_svg(
            json.loads(coal_path.read_text(encoding="utf-8")),
            OUT_DIR / "coalition_bargaining_2027.svg",
        )
    if mcp_path.exists():
        render_mcp_grounding_svg(
            json.loads(mcp_path.read_text(encoding="utf-8")),
            OUT_DIR / "mcp_grounding_vs_vanilla.svg",
        )
    print("Rendered all DVNS SVG charts in", OUT_DIR)


if __name__ == "__main__":
    main()
