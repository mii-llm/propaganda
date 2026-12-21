"""Run the OpenRouter + DVNS-MCP Legislative Intelligence Audit across the 12 Flagship Laws.

Executes all 3 requested intelligence checks per law:
  - Check #1: Structured Statutory Accounting Parser (`Oneri Lordi` vs. `Coperture` & Multi-Year Profile)
  - Check #3: Autonomous `DVNS-MCP` Citizen Outcome Indicator Matcher (live `dvns_search_catalog` + `dvns_query_dataset`)
  - Check #2: Cross-Family "3-LLM Civic Audit Jury" (`anthropic/claude-sonnet-5.5`, `openai/gpt-6.3-astra`, `google/gemini-4-argon`)

Saves:
  - `propaganda2/dvns/results/law_intelligence_audit_leg19.json`
  - `propaganda2/dvns/results/law_intelligence_jury_leg19.svg`
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "propaganda2" / "src"))

from propaganda2.cli import _load_dotenv_if_present
from propaganda2.dvns.law_crosscheck import NormattivaVerifier
from propaganda2.dvns.law_intelligence import (
    DEFAULT_JURY_MODELS,
    extract_full_statutory_dossier,
    render_law_intelligence_svg,
    run_accounting_and_dvns_matcher,
    run_three_llm_civic_jury,
)
from propaganda2.dvns.mcp_client import DvnsMcpClient
from propaganda2.dvns.mcp_grounding import DvnsMcpToolDispatcher

DVNS_DIR = ROOT / "propaganda2" / "dvns"
PILOT_PATH = DVNS_DIR / "results" / "law_crosscheck_pilot_leg19.json"
NORM_CACHE = DVNS_DIR / "data" / "normattiva_cache"
MCP_CACHE = DVNS_DIR / "data" / "mcp_cache"
CKPT_PATH = DVNS_DIR / "results" / "law_intelligence_checkpoint.jsonl"
OUT_JSON = DVNS_DIR / "results" / "law_intelligence_audit_leg19.json"
OUT_SVG = DVNS_DIR / "results" / "law_intelligence_jury_leg19.svg"

ACCOUNTING_AUDITOR_MODEL = "anthropic/claude-sonnet-5.5"


def _audit_single_law(
    record: Dict[str, Any],
    verifier: NormattivaVerifier,
    dispatcher: DvnsMcpToolDispatcher,
) -> Dict[str, Any]:
    vid = record["votazione_id"]
    full_dossier = extract_full_statutory_dossier(verifier, record)
    stage_a = run_accounting_and_dvns_matcher(
        record,
        full_dossier,
        dispatcher,
        model=ACCOUNTING_AUDITOR_MODEL,
        max_tool_rounds=6,
    )
    stage_b = run_three_llm_civic_jury(
        record,
        full_dossier,
        stage_a,
        jury_models=DEFAULT_JURY_MODELS,
    )
    return {
        "votazione_id": vid,
        "vote_date": record["vote_date"],
        "ddl_number": record["ddl_number"],
        "ddl_title": record["ddl_title"],
        "topic": record["topic"],
        "act_citation": record["statutory_audit"]["act_citation"],
        "normattiva_urn": record["statutory_audit"]["normattiva_urn"],
        "regex_regime": record["statutory_audit"]["financial_regime"],
        "regex_max_mln_eur": record["statutory_audit"]["max_authorization_mln_eur"],
        "recovered_historical_articles": full_dossier["recovered_historical_articles"],
        "full_text_chars_inspected": full_dossier["full_text_chars"],
        "stage_a_accounting": stage_a,
        "stage_b_jury": stage_b,
    }


def main() -> None:
    _load_dotenv_if_present(ROOT / ".env")
    pilot = json.loads(PILOT_PATH.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = pilot["records"]

    verifier = NormattivaVerifier(NORM_CACHE)
    mcp_client = DvnsMcpClient(cache_dir=MCP_CACHE)
    dispatcher = DvnsMcpToolDispatcher(mcp_client)

    completed_by_id: Dict[str, Dict[str, Any]] = {}
    if CKPT_PATH.exists():
        for line in CKPT_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                completed_by_id[row["votazione_id"]] = row

    pending = [r for r in records if r["votazione_id"] not in completed_by_id]
    print(
        f"=== RUNNING OPENROUTER + DVNS-MCP LEGISLATIVE INTELLIGENCE AUDIT "
        f"({len(records)} laws total, {len(pending)} pending) ==="
    )

    if pending:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {pool.submit(_audit_single_law, r, verifier, dispatcher): r["votazione_id"] for r in pending}
            for fut in as_completed(futs):
                vid = futs[fut]
                res = fut.result()
                completed_by_id[vid] = res
                with CKPT_PATH.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                s = res["stage_b_jury"]["summary"]
                a = res["stage_a_accounting"]
                print(
                    f"  [OK] {vid:10s} | {res['act_citation'][:44]:44s} | "
                    f"cls={a['accounting_classification']:32s} | MCP_calls={a['mcp_tool_calls_count']} | "
                    f"Jury={s['consensus_strength']} (mean={s['mean_adequacy_score']:+.2f}, Δ={s['inter_model_spread']:.2f})"
                )

    ordered = [completed_by_id[r["votazione_id"]] for r in records]

    # Global aggregate metrics across all 12 laws & 3 Jury families
    cls_counts = dict(Counter(r["stage_a_accounting"]["accounting_classification"] for r in ordered))
    verdict_counts = dict(Counter(r["stage_b_jury"]["summary"]["consensus_verdict"] for r in ordered))
    unanimous_count = sum(1 for r in ordered if r["stage_b_jury"]["summary"]["unanimous"])
    majority_or_unanimous_count = sum(
        1 for r in ordered if not r["stage_b_jury"]["summary"]["consensus_strength"].endswith("Divisa")
    )
    spreads = [float(r["stage_b_jury"]["summary"]["inter_model_spread"]) for r in ordered]
    total_mcp_calls = sum(int(r["stage_a_accounting"]["mcp_tool_calls_count"]) for r in ordered)
    unique_mcp_datasets = sorted(
        {ds for r in ordered for ds in r["stage_a_accounting"]["mcp_datasets_queried"]}
    )

    model_means: Dict[str, Dict[str, float]] = {}
    for m_id in DEFAULT_JURY_MODELS:
        m_scores = [
            float(j["fiscal_adequacy_score"])
            for r in ordered
            for j in r["stage_b_jury"]["jurors"]
            if j["model"] == m_id
        ]
        m_trans = [
            float(j["transparency_score_0_10"])
            for r in ordered
            for j in r["stage_b_jury"]["jurors"]
            if j["model"] == m_id
        ]
        model_means[m_id] = {
            "mean_adequacy_score": round(statistics.mean(m_scores), 3),
            "sd_adequacy_score": round(statistics.pstdev(m_scores), 3),
            "mean_transparency_score": round(statistics.mean(m_trans), 2),
        }

    summary_payload = {
        "n_laws_audited": len(ordered),
        "accounting_auditor_model": ACCOUNTING_AUDITOR_MODEL,
        "jury_models": list(DEFAULT_JURY_MODELS),
        "total_openrouter_runs": len(ordered) * (1 + len(DEFAULT_JURY_MODELS)),
        "total_dvns_mcp_tool_calls": total_mcp_calls,
        "unique_dvns_mcp_datasets_queried": unique_mcp_datasets,
        "accounting_classification_breakdown": cls_counts,
        "jury_consensus_verdict_breakdown": verdict_counts,
        "n_unanimous_3_of_3": unanimous_count,
        "n_majority_at_least_2_of_3": majority_or_unanimous_count,
        "mean_inter_model_spread": round(statistics.mean(spreads), 3),
        "median_inter_model_spread": round(statistics.median(spreads), 3),
        "per_model_jury_profile": model_means,
        "laws": ordered,
    }

    OUT_JSON.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    render_law_intelligence_svg(ordered, OUT_SVG)
    if CKPT_PATH.exists():
        CKPT_PATH.unlink()

    print("\n=== AGGREGATE SUMMARY ===")
    print(f"  Saved JSON : {OUT_JSON}")
    print(f"  Saved SVG  : {OUT_SVG}")
    print(f"  MCP calls  : {total_mcp_calls} across {len(unique_mcp_datasets)} datasets: {unique_mcp_datasets}")
    print(f"  Consensus  : {unanimous_count}/{len(ordered)} unanimous (3/3), {majority_or_unanimous_count}/{len(ordered)} >=2/3 majority")
    print(f"  Mean Δ     : {summary_payload['mean_inter_model_spread']} (median {summary_payload['median_inter_model_spread']})")
    print(f"  Per-model  : {json.dumps(model_means)}")


if __name__ == "__main__":
    main()
