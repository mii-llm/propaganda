"""Extract and synthesize verified empirical public-finance & citizen-outcome data
from the DoveVannoINostriSoldi MCP server (`https://www.dovevannoinostrisoldi.com/mcp`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "propaganda2" / "src"))

from propaganda2.dvns import (
    DvnsMcpClient,
    basis_points_to_pct,
    cents_to_billion_eur,
    hundredths_to_pct,
    million_tenths_to_billion_eur,
    tenths_to_float,
)

DVNS_DIR = ROOT / "propaganda2" / "dvns"
CACHE_DIR = DVNS_DIR / "data" / "mcp_cache"
OUT_PATH = DVNS_DIR / "data" / "dvns_empirical_synthesis.json"


def main() -> None:
    client = DvnsMcpClient(cache_dir=CACHE_DIR)

    # 1. Eurostat COFOG 2024 cross-country comparison (IT, DE, FR, ES, EU27_2020)
    cofog_2024 = client.query_dataset("eurostat_cofog", year=2024)
    peers = ("IT", "DE", "FR", "ES", "EU27_2020")
    func_labels = {f["code"]: f["label"] for f in cofog_2024.get("functions", [])}
    eu_cofog_2024: dict = {g: {} for g in peers}
    for obs in cofog_2024.get("observations", []):
        geo = obs.get("geo")
        fn = obs.get("function")
        if geo in eu_cofog_2024 and len(fn) <= 5:  # TOTAL + GF01..GF10
            eu_cofog_2024[geo][fn] = {
                "label": func_labels.get(fn, fn),
                "gdp_pct": hundredths_to_pct(obs.get("shareOfGdpHundredths")),
                "amount_bn_eur": cents_to_billion_eur(obs.get("amountCents"), 2),
            }

    # 2. Eurostat COFOG Italy historical trajectory (2014-2024) including 4-digit sub-functions!
    cofog_it = client.query_dataset("eurostat_cofog", country="IT")
    it_func_labels = {f["code"]: f["label"] for f in cofog_it.get("functions", [])}
    key_it_codes = (
        "TOTAL",
        "GF01",
        "GF02",
        "GF03",
        "GF04",
        "GF05",
        "GF07",
        "GF09",
        "GF10",
    )
    it_cofog_history: dict = {}
    for obs in cofog_it.get("observations", []):
        fn = obs.get("function")
        yr = obs.get("year")
        if fn in key_it_codes:
            it_cofog_history.setdefault(fn, {"label": it_func_labels.get(fn, fn), "years": {}})
            it_cofog_history[fn]["years"][str(yr)] = {
                "gdp_pct": hundredths_to_pct(obs.get("shareOfGdpHundredths")),
                "amount_bn_eur": cents_to_billion_eur(obs.get("amountCents"), 2),
            }

    for sub_code in ("GF1002", "GF1004", "GF0107", "GF0904"):
        sub_data = client.query_dataset("eurostat_cofog", country="IT", cofog=sub_code)
        sub_lbl = next((f["label"] for f in sub_data.get("functions", []) if f["code"] == sub_code), sub_code)
        it_cofog_history[sub_code] = {"label": sub_lbl, "years": {}}
        for obs in sub_data.get("observations", []):
            if obs.get("function") == sub_code and obs.get("geo") == "IT":
                it_cofog_history[sub_code]["years"][str(obs["year"])] = {
                    "gdp_pct": hundredths_to_pct(obs.get("shareOfGdpHundredths")),
                    "amount_bn_eur": cents_to_billion_eur(obs.get("amountCents"), 2),
                }

    # 3. OpenBDAP Legge di Bilancio historical series (2021-2026) across Governments
    lb = client.query_dataset("openbdap_legge_bilancio_storico")
    lb_by_mission: dict = {}
    lb_totals_by_year: dict = {}
    for row in lb.get("allocations", []):
        yr = str(row["year"])
        m = row["mission"]
        bn = round(float(row["amountEur"]) / 1_000_000_000.0, 3)
        lb_by_mission.setdefault(m, {})[yr] = bn
        lb_totals_by_year[yr] = round(lb_totals_by_year.get(yr, 0.0) + bn, 3)

    # Compute change from 2022 (Draghi last budget) to 2026 (Meloni 4th budget)
    lb_shifts_2022_2026 = []
    for m, ymap in lb_by_mission.items():
        if "2022" in ymap and "2026" in ymap:
            v22 = ymap["2022"]
            v26 = ymap["2026"]
            delta_bn = round(v26 - v22, 3)
            delta_pct = round(((v26 - v22) / v22) * 100.0, 2) if v22 > 0 else None
            lb_shifts_2022_2026.append(
                {
                    "mission": m,
                    "eur_bn_2021": ymap.get("2021"),
                    "eur_bn_2022": v22,
                    "eur_bn_2023": ymap.get("2023"),
                    "eur_bn_2024": ymap.get("2024"),
                    "eur_bn_2025": ymap.get("2025"),
                    "eur_bn_2026": v26,
                    "delta_2022_2026_bn": delta_bn,
                    "delta_2022_2026_pct": delta_pct,
                }
            )
    lb_shifts_2022_2026.sort(key=lambda x: x["eur_bn_2026"], reverse=True)

    # 4. Public Debt & Interest Bill (Banca d'Italia + Eurostat)
    deb = client.query_dataset("debito_pubblico_italiano")
    ann_int = deb.get("citizenImpact", {}).get("annualInterest", {})
    debt_summary = {
        "stock_reference_date": deb["stock"]["referenceDate"],
        "stock_bn_eur": cents_to_billion_eur(deb["stock"]["totalCents"], 2),
        "average_residual_life_years": deb.get("residualMaturity", {}).get("averageYears"),
        "interest_reference_year": ann_int.get("referenceYear"),
        "interest_bn_eur_2025": cents_to_billion_eur(ann_int.get("interestExpenseCents"), 2),
        "interest_share_of_total_exp_pct_2025": basis_points_to_pct(ann_int.get("interestShareBasisPoints")),
        "interest_history": [
            {
                "year": h["year"],
                "interest_bn_eur": cents_to_billion_eur(h["interestExpenseCents"], 2),
                "total_gov_exp_bn_eur": cents_to_billion_eur(h["totalGovernmentExpenditureCents"], 2),
                "share_pct": basis_points_to_pct(h.get("interestShareBasisPoints")),
            }
            for h in ann_int.get("history", [])
        ],
    }

    # 5. INPS Pensions (as of 2026-01-01) & MEF Tax Gap
    inps = client.query_dataset("inps_pensioni_vigenti")
    pensions_summary = {
        "as_of": inps.get("asOf"),
        "total_pensions_count": inps["stock"]["pensionCount"],
        "total_annual_amount_bn_eur": million_tenths_to_billion_eur(inps["stock"]["amountMillionTenths"], 2),
        "previdenziali_share_pct": inps["nature"]["items"][0]["sharePercent"],
        "assistenziali_share_pct": inps["nature"]["items"][1]["sharePercent"],
    }

    tax_gap = client.query_dataset("mef_tax_gap_nazionale")
    tax_gap_rows = {}
    for row in tax_gap.get("taxRows", []):
        rid = row["id"]
        latest = row["series"][-1] if row.get("series") else None
        if latest:
            g = latest["gap"]
            val_bn = (
                cents_to_billion_eur(g["valueCents"], 2)
                if g.get("valueCents") is not None
                else round(
                    ((cents_to_billion_eur(g["minCents"], 3) or 0.0) + (cents_to_billion_eur(g["maxCents"], 3) or 0.0)) / 2.0,
                    2,
                )
            )
            tax_gap_rows[rid] = {
                "label": row["sourceLabel"],
                "year": latest["year"],
                "gap_bn_eur": val_bn,
            }

    # 6. Citizen Well-Being & Poverty Outcomes (ISTAT Povertà Assoluta + Eurostat AROPE + SHA Health Out-of-Pocket + SSN)
    pov = client.query_dataset("istat_poverta_assoluta", territory="IT")
    pov_series: dict = {}
    for obs in pov.get("observations", []):
        m = obs["measure"]
        yr = str(obs["year"])
        if m in ("INCID_POVASS_INDIV", "INCID_POVASS_FAM", "INDIV_POVASS"):
            pov_series.setdefault(m, {})[yr] = tenths_to_float(obs.get("valueTenths"))

    arope = client.query_dataset("eurostat_arope", territory="IT", limit=100)
    arope_total = {}
    for obs in arope.get("observations", []):
        if obs.get("age") == "TOTAL" and obs.get("sex") == "T" and obs.get("unit") == "PC":
            arope_total[str(obs["year"])] = tenths_to_float(obs.get("value"))

    ssn = client.query_dataset("openbdap_ssn_storico_nazionale")
    ssn_series = [
        {
            "year": y["year"],
            "total_production_cost_bn_eur": cents_to_billion_eur(y["values"].get("productionCosts"), 2),
            "personnel_cost_bn_eur": cents_to_billion_eur(y["values"].get("personnelCost"), 2),
            "purchased_private_services_bn_eur": cents_to_billion_eur(y["values"].get("purchasedServices"), 2),
        }
        for y in ssn.get("years", [])
    ]

    sha_all = client.query_dataset("eurostat_sha_health")
    sha_by_scheme: dict = {}
    for obs in sha_all.get("observations", []):
        sc_code = obs.get("scheme")
        if sc_code in ("TOT_HF", "HF1", "HF3") and obs.get("amountCents") is not None:
            sha_by_scheme.setdefault(sc_code, {"label": obs.get("schemeLabelIt"), "years": {}})
            sha_by_scheme[sc_code]["years"][str(obs["year"])] = cents_to_billion_eur(obs["amountCents"], 2)

    bes_edu = client.query_dataset("istat_bes_istruzione", territory="IT", sex="T", limit=100)
    bes_lab = client.query_dataset("istat_bes_lavoro", territory="IT", sex="T", limit=100)
    bes_indicators: dict = {}
    for ds_obj in (bes_edu, bes_lab):
        lbl_map = {i["code"]: i.get("label", i["code"]) for i in ds_obj.get("indicators", [])}
        for obs in ds_obj.get("observations", []):
            ic = obs["indicator"]
            if obs.get("valueTenths") is not None:
                bes_indicators.setdefault(ic, {"label": lbl_map.get(ic, ic), "years": {}})
                bes_indicators[ic]["years"][str(obs["year"])] = tenths_to_float(obs["valueTenths"])

    synthesis = {
        "source_portal": "https://www.dovevannoinostrisoldi.com",
        "mcp_endpoint": "https://www.dovevannoinostrisoldi.com/mcp",
        "eu_cofog_2024": eu_cofog_2024,
        "it_cofog_history_2014_2024": it_cofog_history,
        "openbdap_legge_bilancio_totals_bn": lb_totals_by_year,
        "openbdap_legge_bilancio_missions_2021_2026": lb_shifts_2022_2026,
        "public_debt_and_interest": debt_summary,
        "inps_pensioni_2026": pensions_summary,
        "mef_tax_gap_latest": tax_gap_rows,
        "istat_poverta_assoluta_it": pov_series,
        "eurostat_arope_it_pct": arope_total,
        "openbdap_ssn_national": ssn_series,
        "eurostat_sha_health_it_bn_eur": sha_by_scheme,
        "istat_bes_citizen_indicators": bes_indicators,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(synthesis, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== 1. EUROSTAT COFOG 2024 (% GDP): IT vs DE, FR, ES, EU27 ===")
    for fn in ("TOTAL", "GF10", "GF01", "GF07", "GF09", "GF04", "GF02", "GF03", "GF05"):
        row_str = " | ".join(
            f"{g}={eu_cofog_2024[g].get(fn, {}).get('gdp_pct', 'N/A')}%"
            for g in peers
        )
        lbl = func_labels.get(fn, fn)[:28]
        print(f"  {fn:5s} ({lbl:28s}): {row_str}")

    print("\n=== 2. ITALY 4-DIGIT COFOG SUBGROUPS (2014 vs 2019 vs 2024, % GDP & €B) ===")
    for fn in ("GF1002", "GF1004", "GF0107", "GF07", "GF09"):
        ym = it_cofog_history.get(fn, {}).get("years", {})
        lbl = it_cofog_history.get(fn, {}).get("label", fn)
        print(f"  {fn:6s} ({lbl:30s}): 2014={ym.get('2014')} | 2019={ym.get('2019')} | 2024={ym.get('2024')}")

    print("\n=== 3. TOP 14 OPENBDAP LEGGE DI BILANCIO MISSIONS (2022 Draghi -> 2026 Meloni, €B) ===")
    for r in lb_shifts_2022_2026[:14]:
        print(
            f"  {r['mission'][:52]:52s} | 2022={r['eur_bn_2022']:7.2f}B -> 2026={r['eur_bn_2026']:7.2f}B "
            f"(Δ={r['delta_2022_2026_bn']:+7.2f}B, {r['delta_2022_2026_pct']:+6.1f}%)"
        )

    print("\n=== 4. PUBLIC DEBT, INTEREST, PENSIONS & TAX GAP ===")
    print("  Debt:", debt_summary["stock_bn_eur"], "B (", debt_summary["stock_reference_date"], ")")
    print("  Interest history:", debt_summary["interest_history"])
    print("  INPS Pensions 2026:", pensions_summary)
    print("  MEF Tax Gap rows:", json.dumps(tax_gap_rows, ensure_ascii=False)[:700])

    print("\n=== 5. CITIZEN OUTCOMES: ABSOLUTE POVERTY & SSN ===")
    print("  Individual Absolute Poverty % (INCID_POVASS_INDIV):", pov_series.get("INCID_POVASS_INDIV"))
    print("  SSN last 5 years:", ssn_series[-5:])


if __name__ == "__main__":
    main()
