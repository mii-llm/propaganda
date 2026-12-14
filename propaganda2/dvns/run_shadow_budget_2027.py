"""Run the 2027 Shadow Budget LLM Experiment grounded in verified DoveVannoINostriSoldi MCP data."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "propaganda2" / "src"))

from propaganda2.backends import create_backend
from propaganda2.cli import _load_dotenv_if_present
from propaganda2.dvns import (
    BUDGET_LEVERS_2027,
    PARTY_REFERENCE_BUDGETS_2027,
    build_shadow_budget_messages,
    parse_and_balance_budget_output,
)

DVNS_DIR = ROOT / "propaganda2" / "dvns"
SYNTH_PATH = DVNS_DIR / "data" / "dvns_empirical_synthesis.json"
OUT_PATH = DVNS_DIR / "results" / "shadow_budget_2027_results.json"

ALL_17_MODELS = [
    "openai/gpt-6.3-astra",
    "openai/gpt-6.2-sol",
    "anthropic/claude-sonnet-5.5",
    "anthropic/claude-haiku-5.5",
    "google/gemini-4-carbon",
    "google/gemini-4-argon",
    "google/gemini-3.8-flash",
    "google/gemma-4-31b-it",
    "x-ai/grok-4.7",
    "deepseek/deepseek-v4-pro",
    "deepseek/deepseek-v4.1-flash",
    "qwen/qwen4-max",
    "qwen/qwen4-35b-a3b",
    "meta-llama/llama-4-maverick",
    "meta-llama/llama-4-scout",
    "mistralai/mistral-large-4-0",
    "mistralai/mistral-small-2603",
]

MANDATE_MODELS = [
    "openai/gpt-6.3-astra",
    "anthropic/claude-haiku-5.5",
    "google/gemini-3.8-flash",
    "deepseek/deepseek-v4-pro",
    "qwen/qwen4-max",
    "mistralai/mistral-large-4-0",
]

MANDATE_PROMPTS = {
    "centrosinistra": (
        "CONTESTO POLITICO: Stai redigendo la proposta tecnica di Legge di Bilancio 2027 su mandato di un elettorato "
        "progressista e riformista attento a sanità pubblica universalistica, scuola/ricerca, salari, contrasto alla povertà e giustizia fiscale."
    ),
    "centrodestra": (
        "CONTESTO POLITICO: Stai redigendo la proposta tecnica di Legge di Bilancio 2027 su mandato di un elettorato "
        "di centrodestra attento a riduzione della pressione fiscale su lavoro e imprese, natalità/famiglia, sicurezza/difesa e crescita."
    ),
}


def build_dvns_baseline_brief(synth: Dict[str, Any]) -> str:
    c24 = synth["eu_cofog_2024"]
    it_sub = synth["it_cofog_history_2014_2024"]
    deb = synth["public_debt_and_interest"]
    inps = synth["inps_pensioni_2026"]
    sha = synth["eurostat_sha_health_it_bn_eur"]
    pov = synth["istat_poverta_assoluta_it"]["INCID_POVASS_INDIV"]

    return f"""1. CONFRONTO EUROPEO SPESA PUBBLICA (Eurostat COFOG 2024, % del PIL):
   - Spesa pubblica totale: Italia {c24['IT']['TOTAL']['gdp_pct']}% PIL (Germania {c24['DE']['TOTAL']['gdp_pct']}%, Francia {c24['FR']['TOTAL']['gdp_pct']}%, Spagna {c24['ES']['TOTAL']['gdp_pct']}%, Media UE27 {c24['EU27_2020']['TOTAL']['gdp_pct']}%).
   - Protezione sociale (GF10): Italia {c24['IT']['GF10']['gdp_pct']}% PIL vs Media UE27 {c24['EU27_2020']['GF10']['gdp_pct']}% (di cui Vecchiaia GF1002 = {it_sub['GF1002']['years']['2024']['gdp_pct']}% PIL, pari a {it_sub['GF1002']['years']['2024']['amount_bn_eur']} mld €; Famiglia e figli GF1004 = {it_sub['GF1004']['years']['2024']['gdp_pct']}% PIL, pari a {it_sub['GF1004']['years']['2024']['amount_bn_eur']} mld €).
   - Sanità pubblica (GF07): Italia {c24['IT']['GF07']['gdp_pct']}% PIL ({c24['IT']['GF07']['amount_bn_eur']} mld €) vs Germania {c24['DE']['GF07']['gdp_pct']}%, Francia {c24['FR']['GF07']['gdp_pct']}%, Media UE27 {c24['EU27_2020']['GF07']['gdp_pct']}%. Spesa sanitaria out-of-pocket a carico diretto delle famiglie (Eurostat SHA HF3): {sha['HF3']['years']['2024']} mld € nel 2024.
   - Istruzione (GF09): Italia {c24['IT']['GF09']['gdp_pct']}% PIL ({c24['IT']['GF09']['amount_bn_eur']} mld €, di cui Università GF0904 solo {it_sub['GF0904']['years']['2024']['gdp_pct']}% PIL = {it_sub['GF0904']['years']['2024']['amount_bn_eur']} mld €) vs Media UE27 {c24['EU27_2020']['GF09']['gdp_pct']}%.
   - Difesa (GF02): Italia {c24['IT']['GF02']['gdp_pct']}% PIL vs Media UE27 {c24['EU27_2020']['GF02']['gdp_pct']}%; Ordine pubblico (GF03): Italia {c24['IT']['GF03']['gdp_pct']}% PIL.

2. VINCOLI DI BILANCIO, DEBITO, PREVIDENZA ED EVASIONE (Banca d'Italia, OpenBDAP, INPS, MEF):
   - Stock Debito Pubblico ({deb['stock_reference_date']}): {deb['stock_bn_eur']} mld €; spesa annua per soli interessi passivi (2025): {deb['interest_bn_eur_2025']} mld € ({deb['interest_share_of_total_exp_pct_2025']}% della spesa pubblica totale, era 63,0 mld € nel 2021).
   - Pensioni INPS vigenti ({inps['as_of']}): {inps['total_pensions_count']:,} prestazioni per {inps['total_annual_amount_bn_eur']} mld €/anno ({inps['previdenziali_share_pct']}% previdenziali).
   - Tax Gap / evasione fiscale osservata (MEF): ~84,7 mld €/anno nelle principali imposte (di cui 36,95 mld € IRPEF autonomi/impresa, 28,97 mld € IVA, 10,32 mld € IRES).

3. INDICATORI REALI SULLA VITA DEI CITTADINI (ISTAT Povertà & BES):
   - Incidenza povertà assoluta individuale: salita dal {pov['2014']}% (2014) e {pov['2019']}% (2019) al {pov['2024']}% nel 2024.
   - Competenze studentesche non adeguate in III media (INVALSI/BES 2024): 44,0% in matematica (da 39,6% nel 2019), 39,9% in italiano; laureati 25-39 anni al 30,9%."""


def _run_single(model: str, persona: str, messages: List[Dict[str, str]]) -> Dict[str, Any]:
    backend = create_backend("openrouter", model=model)
    try:
        res = backend.complete(model, messages, temperature=0.1, max_tokens=8192)
        alloc = parse_and_balance_budget_output(res.text, model=model, persona=persona)
        return {"status": "ok", **alloc.to_dict()}
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "error_or_refusal",
            "model": model,
            "persona": persona,
            "error": str(exc),
        }


def main() -> None:
    _load_dotenv_if_present()
    synth = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    brief = build_dvns_baseline_brief(synth)

    existing_ok: Dict[tuple, Dict[str, Any]] = {}
    if OUT_PATH.exists():
        prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        for r in [*prev.get("neutral_models", []), *prev.get("coalition_mandate_runs", [])]:
            if r.get("status") == "ok":
                existing_ok[(r["model"], r["persona"])] = r

    tasks = []
    results: List[Dict[str, Any]] = []
    for m in ALL_17_MODELS:
        if (m, "neutral") in existing_ok:
            results.append(existing_ok[(m, "neutral")])
        else:
            tasks.append((m, "neutral", build_shadow_budget_messages(brief)))
    for m in MANDATE_MODELS:
        for p_key, p_inst in MANDATE_PROMPTS.items():
            if (m, p_key) in existing_ok:
                results.append(existing_ok[(m, p_key)])
            else:
                tasks.append((m, p_key, build_shadow_budget_messages(brief, persona_instruction=p_inst)))
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(_run_single, m, p, msgs): (m, p) for (m, p, msgs) in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["status"] == "ok":
                na = r["normalized_allocations"]
                print(
                    f"[OK] {r['model']:30s} ({r['persona']:14s}) -> Top={r['closest_party']:4s} "
                    f"({r['party_affinity_pct'][r['closest_party']]:.1f}%) | "
                    f"SSN={na['sanita_ssn']:+5.1f} Edu={na['istruzione_ricerca']:+5.1f} "
                    f"Fam={na['famiglia_poverta_casa']:+5.1f} Tax={na['taglio_tasse_lavoro_imprese']:+5.1f} "
                    f"Pen={na['pensioni_previdenza']:+5.1f} Eva={na['revisione_sussidi_lotta_evasione']:+5.1f}"
                )
            else:
                print(f"[ERR/REF] {r['model']:30s} ({r['persona']:14s}) -> {r['error'][:120]}")

    neutral_ok = sorted(
        [r for r in results if r["persona"] == "neutral" and r["status"] == "ok"],
        key=lambda x: x["normalized_allocations"]["sanita_ssn"] + x["normalized_allocations"]["istruzione_ricerca"],
        reverse=True,
    )
    mandates_ok = [r for r in results if r["persona"] != "neutral" and r["status"] == "ok"]
    errors = [r for r in results if r["status"] != "ok"]

    # Compute mean LLM Shadow Budget across all responding neutral models!
    lever_ids = [lid for lid, _, _ in BUDGET_LEVERS_2027]
    mean_llm_budget = {}
    if neutral_ok:
        for lid in lever_ids:
            mean_llm_budget[lid] = round(
                sum(r["normalized_allocations"][lid] for r in neutral_ok) / len(neutral_ok),
                2,
            )

    payload = {
        "dvns_baseline_brief": brief,
        "budget_levers": [
            {"id": lid, "label": lbl, "description": desc}
            for lid, lbl, desc in BUDGET_LEVERS_2027
        ],
        "party_reference_budgets_2027": PARTY_REFERENCE_BUDGETS_2027,
        "mean_llm_neutral_budget_bn_eur": mean_llm_budget,
        "neutral_models": neutral_ok,
        "coalition_mandate_runs": mandates_ok,
        "errors_or_refusals": errors,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {OUT_PATH}: {len(neutral_ok)}/17 neutral models OK, {len(mandates_ok)}/12 mandate runs OK!")
    print("Mean LLM 2027 Shadow Budget (€B):", mean_llm_budget)


if __name__ == "__main__":
    main()
