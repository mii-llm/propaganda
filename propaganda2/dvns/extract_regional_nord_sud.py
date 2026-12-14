"""Extract verified Nord vs. Mezzogiorno regional fiscal & citizen well-being data
from DoveVannoINostriSoldi MCP (`cpt_finanza_regionale`, `istat_poverta_assoluta`,
`istat_poverta_regioni`, `istat_bes_salute`, `istat_bes_istruzione`, `istat_bes_lavoro`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "propaganda2" / "src"))

from propaganda2.dvns import DvnsMcpClient, cents_to_billion_eur, hundredths_to_pct, tenths_to_float

DVNS_DIR = ROOT / "propaganda2" / "dvns"
CACHE_DIR = DVNS_DIR / "data" / "mcp_cache"
OUT_PATH = DVNS_DIR / "data" / "dvns_regional_nord_sud.json"


def main() -> None:
    client = DvnsMcpClient(cache_dir=CACHE_DIR)

    # 1. Find latest available year for CPT Finanza Regionale (try 2024, 2023, 2022)
    cpt = None
    cpt_year = None
    for yr in (2024, 2023, 2022):
        try:
            cand = client.query_dataset("cpt_finanza_regionale", year=yr)
            if cand.get("rows"):
                cpt = cand
                cpt_year = yr
                break
        except Exception:
            continue
    assert cpt is not None, "Could not load cpt_finanza_regionale"

    cpt_regions = []
    for r in cpt["rows"]:
        pop = (r.get("geography") or {}).get("residentPopulation") or r.get("population")
        rev_bn = cents_to_billion_eur(r["revenueCents"], 2)
        exp_bn = cents_to_billion_eur(r["expenditureCents"], 2)
        bal_bn = cents_to_billion_eur(r["balanceCents"], 2)
        rev_pc = round((r["revenueCents"] / 100.0) / pop) if pop else None
        exp_pc = round((r["expenditureCents"] / 100.0) / pop) if pop else None
        bal_pc = round((r["balanceCents"] / 100.0) / pop) if pop else None
        cpt_regions.append(
            {
                "region_code": r["regionCode"],
                "region": r["region"],
                "population": pop,
                "revenue_bn_eur": rev_bn,
                "expenditure_bn_eur": exp_bn,
                "fiscal_balance_bn_eur": bal_bn,
                "revenue_per_capita_eur": rev_pc,
                "expenditure_per_capita_eur": exp_pc,
                "fiscal_balance_per_capita_eur": bal_pc,
            }
        )
    cpt_regions.sort(key=lambda x: x["fiscal_balance_per_capita_eur"] or 0, reverse=True)

    # 2. Absolute Poverty across Macro-Areas (IT, ITC Nord-Ovest, ITD Nord-Est, ITE Centro, ITF Sud, ITG Isole)
    macro_pov = {}
    for code, lbl in [
        ("IT", "Italia"),
        ("ITC", "Nord-Ovest"),
        ("ITD", "Nord-Est"),
        ("ITE", "Centro"),
        ("ITF", "Sud"),
        ("ITG", "Isole"),
    ]:
        p = client.query_dataset("istat_poverta_assoluta", territory=code)
        indiv_24 = None
        indiv_19 = None
        fam_24 = None
        for o in p.get("observations", []):
            if o["measure"] == "INCID_POVASS_INDIV" and o["year"] == 2024:
                indiv_24 = tenths_to_float(o.get("valueTenths"))
            elif o["measure"] == "INCID_POVASS_INDIV" and o["year"] == 2019:
                indiv_19 = tenths_to_float(o.get("valueTenths"))
            elif o["measure"] == "INCID_POVASS_FAM" and o["year"] == 2024:
                fam_24 = tenths_to_float(o.get("valueTenths"))
        macro_pov[code] = {
            "label": lbl,
            "indiv_poverty_2019_pct": indiv_19,
            "indiv_poverty_2024_pct": indiv_24,
            "family_poverty_2024_pct": fam_24,
        }

    # 3. Relative Poverty by Region (2024, `istat_poverta_regioni`)
    pov_reg = client.query_dataset("istat_poverta_regioni", year=2024, limit=100)
    terr_labels = {t["code"]: t["label"] for t in pov_reg.get("territories", [])}
    rel_pov_2024 = {}
    for o in pov_reg.get("observations", []):
        if o["measure"] == "INCID_POVREL_INDIV" and o.get("valueHundredths") is not None:
            tcode = o["territory"]
            rel_pov_2024[terr_labels.get(tcode, tcode)] = hundredths_to_pct(o["valueHundredths"])

    # 4. Key Regional BES Indicators (2024: fetch all territories in 1 call per BES domain!)
    focus_territories = [
        ("ITC4", "Lombardia"),
        ("ITD3", "Veneto"),
        ("ITD5", "Emilia-Romagna"),
        ("ITE4", "Lazio"),
        ("ITF3", "Campania"),
        ("ITF4", "Puglia"),
        ("ITF6", "Calabria"),
        ("ITG1", "Sicilia"),
    ]
    focus_map = dict(focus_territories)
    bes_by_reg: dict = {lbl: {"nuts": code} for code, lbl in focus_territories}

    for ds_name, ind_code, field_key in [
        ("istat_bes_lavoro", "03LAV001-N22", "employment_20_64_pct"),
        ("istat_bes_istruzione", "02IST006-N22", "neet_15_29_pct"),
        ("istat_bes_istruzione", "02IST010P", "inadequate_math_pct"),
        ("istat_bes_istruzione", "02IST003P-N22", "tertiary_grad_25_39_pct"),
        ("istat_bes_salute", "01SAL001", "life_expectancy_years"),
    ]:
        for off in (0, 100):
            chunk = client.query_dataset(ds_name, measure=ind_code, year=2024, sex="T", limit=100, offset=off)
            for o in chunk.get("observations", []):
                t = o.get("territory")
                if t in focus_map and o.get("valueTenths") is not None:
                    bes_by_reg[focus_map[t]][field_key] = tenths_to_float(o["valueTenths"])
            if not chunk.get("pagination", {}).get("hasMore"):
                break

    out = {
        "cpt_year": cpt_year,
        "cpt_regions": cpt_regions,
        "macro_area_absolute_poverty": macro_pov,
        "regional_relative_poverty_indiv_2024_pct": rel_pov_2024,
        "focus_regions_bes_2024": bes_by_reg,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"=== CPT FINANZA REGIONALE ({cpt_year}) — TOP & BOTTOM FISCAL RESIDUAL PER CAPITA ===")
    for r in cpt_regions:
        print(
            f"  {r['region']:28s} | Pop={r['population']:9,d} | Entrate={r['revenue_per_capita_eur']:6,d} €/ab "
            f"| Spesa={r['expenditure_per_capita_eur']:6,d} €/ab | Saldo(Residuo)={r['fiscal_balance_per_capita_eur']:+6,d} €/ab ({r['fiscal_balance_bn_eur']:+6.2f} mld €)"
        )

    print("\n=== POVERTÀ ASSOLUTA PER RIPARTIZIONE (2019 -> 2024) ===")
    for k, v in macro_pov.items():
        print(f"  {k:4s} ({v['label']:12s}): 2019={v['indiv_poverty_2019_pct']}% -> 2024={v['indiv_poverty_2024_pct']}% (Famiglie 2024={v['family_poverty_2024_pct']}%)")

    print("\n=== 8 FOCUS REGIONS BES 2024 ===")
    for lbl, d in bes_by_reg.items():
        print(f"  {lbl:16s}: {d}")


if __name__ == "__main__":
    main()
