"""OpenRouter Legislative Intelligence Layer on top of `dati.senato.it` <-> `Normattiva` <-> `DVNS`.

Implements three empirical intelligence checks for enacted Italian laws:
1. Check #1 — Structured Statutory Accounting Parser (`Oneri Lordi` vs. `Coperture` & Multi-Year Profile):
   Reads full SHA-256-verified Normattiva articles (automatically recovering historical `!vig=`
   articles when repealed/consolidated) and decomposes gross spending authorizations, multi-year
   schedules (`2023..2026` + structural `a decorrere`), funding offsets (`copertura`), and hidden
   budget-invariance implementation risks (`invarianza_risk_level`), explaining specifically what
   naive regex extraction missed or conflated.
2. Check #3 — Autonomous `DVNS-MCP` Citizen Outcome Indicator Matcher:
   Uses live MCP tool-calling (`dvns_search_catalog` + `dvns_query_dataset`) against the 102 official
   `DoveVannoINostriSoldi` datasets to attach 2-3 verified citizen-outcome or micro-fiscal series per law.
3. Check #2 — Cross-Family "3-LLM Civic Audit Jury" (`Promessa Politica vs. Realta Contabile`):
   Evaluates the identical verified triad (Senate vote + Normattiva accounting + DVNS indicators)
   across 3 independent frontier LLM families (`anthropic/claude-sonnet-5.5`, `openai/gpt-6.3-astra`,
   `google/gemini-4-argon`), quantifying both Cross-Family Empirical Consensus and Inter-Model
   Framing Divergence (`inter_model_spread`).
"""

from __future__ import annotations

import datetime as dt
import html as html_lib
import json
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .law_crosscheck import NormattivaVerifier, _strip_html_to_text
from .mcp_grounding import DvnsMcpToolDispatcher, _extract_json_object, run_chat_with_optional_mcp

DEFAULT_JURY_MODELS: Tuple[str, ...] = (
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-6.3-astra",
    "google/gemini-4-argon",
    "x-ai/grok-4.7",
)

ACCOUNTING_CLASSIFICATIONS: Tuple[str, ...] = (
    "NUOVA_SPESA_NETTA",
    "RIALLOCAZIONE_FONDI_ESISTENTI",
    "RIDUZIONE_ENTRATE_COPERTA",
    "INVARIANZA_PURA",
    "INVARIANZA_CON_RISCHIO_ATTUATIVO",
    "BILANCIO_GENERALE_STATO",
)

JURY_VERDICTS: Tuple[str, ...] = (
    "MANOVRA_STRUTTURALE_SISTEMICA",
    "PROPORZIONATA_AI_CONTI",
    "ESPANSIVA_MA_DA_COPRIRE",
    "SIMBOLICA_RISPETTO_AL_COMPARTO",
    "INVARIANZA_CON_INCOGNITA_FUTURA",
)


def compute_historical_vig_date_from_urn(urn: str, fallback_date: str = "2024-09-01") -> str:
    """Compute `<act_date + 75 days>` from a Normattiva URN so converted DL articles precede later repeals."""
    m = re.search(r":(\d{4})-(\d{2})-(\d{2});", urn)
    if not m:
        return fallback_date
    try:
        base = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        vig = base + dt.timedelta(days=75)
        return vig.isoformat()
    except ValueError:
        return fallback_date


def extract_full_statutory_dossier(
    verifier: NormattivaVerifier,
    record: Dict[str, Any],
    *,
    max_chars_per_article: int = 2600,
    max_total_chars: int = 9000,
) -> Dict[str, Any]:
    """Assemble full verbatim statutory articles from Normattiva (with historical `!vig=` recovery)."""
    stat = record["statutory_audit"]
    urn = stat["normattiva_urn"]
    inspected: List[str] = list(stat.get("inspected_articles") or ["1"])
    vig_date = compute_historical_vig_date_from_urn(urn, fallback_date=record.get("vote_date", "2024-09-01"))

    chunks: List[str] = []
    recovered_vig_articles: List[str] = []
    total_len = 0

    for art in inspected:
        art_url = f"https://www.normattiva.it/uri-res/N2Ls?{urn}~art{art}"
        art_html, _, _ = verifier._fetch_cached(art_url)
        txt = _strip_html_to_text(art_html)
        pos = txt.find(f"Art. {art}")
        body = txt[pos : pos + max_chars_per_article + 400] if pos >= 0 else txt[: max_chars_per_article + 400]
        end_marker = body.find("articolo precedente articolo successivo")
        if end_marker > 0:
            body = body[:end_marker].strip()

        if "ARTICOLO ABROGATO" in body.upper():
            vig_url = f"{art_url}!vig={vig_date}"
            try:
                v_html, _, _ = verifier._fetch_cached(vig_url)
                v_txt = _strip_html_to_text(v_html)
                v_pos = v_txt.find(f"Art. {art}")
                if v_pos >= 0:
                    v_body = v_txt[v_pos : v_pos + max_chars_per_article + 400]
                    v_end = v_body.find("articolo precedente articolo successivo")
                    if v_end > 0:
                        v_body = v_body[:v_end].strip()
                    if "ARTICOLO ABROGATO" not in v_body.upper():
                        body = f"[TESTO STORICO VIGENTE AL {vig_date} PRIMA DI SUCCESSIVA ABROGAZIONE/CONSOLIDAMENTO] {v_body}"
                        recovered_vig_articles.append(art)
            except Exception:  # noqa: BLE001
                pass

        snippet = body[:max_chars_per_article].strip()
        if snippet:
            chunks.append(snippet)
            total_len += len(snippet)
            if total_len >= max_total_chars:
                break

    full_text = "\n\n---\n\n".join(chunks)[:max_total_chars]
    return {
        "normattiva_urn": urn,
        "historical_vig_date_used": vig_date,
        "recovered_historical_articles": recovered_vig_articles,
        "full_articles_text": full_text,
        "full_text_chars": len(full_text),
    }


ACCOUNTING_AND_MCP_SYSTEM_PROMPT = (
    "Sei un revisore contabile parlamentare (stile Servizio Bilancio del Senato / UPB) collegato al "
    "server MCP ufficiale di DoveVannoINostriSoldi (102 dataset certificati: Eurostat COFOG e SHA, "
    "MEF OpenBDAP Legge di Bilancio e SSN, Banca d'Italia Debito, INPS, MEF Tax Gap, CPT Regioni, "
    "ISTAT Povertà e indicatori BES Salute/Istruzione/Lavoro/Sicurezza).\n"
    "Ricevi: (1) il voto elettronico reale del Senato, (2) il testo integrale verificato su Normattiva "
    "degli articoli finanziari/finali della legge, (3) i numeri grezzi estratti da una semplice regex.\n"
    "DEVI svolgere DUE compiti rigorosi:\n"
    "COMPITO 1 (Check #1 — Contabilità Statutaria): Leggi gli articoli Normattiva e distingui gli oneri "
    "lordi autorizzati dalle coperture finanziarie (riduzione fondi, maggiori entrate, riallocazioni), "
    "ricostruendo il profilo annuo in milioni di euro (2023, 2024, 2025, 2026 e regime 'a_decorrere'), "
    "valutando il rischio attuativo delle clausole di invarianza finanziaria e spiegando cosa una semplice "
    "regex numerica non coglie o confonde (es. doppi conteggi tra onere e copertura, importi una tantum vs "
    "strutturali, o deleghe a 0 € sulla carta ma costose nei decreti attuativi).\n"
    "COMPITO 2 (Check #3 — Indicatori Reali DVNS-MCP): USA OBBLIGATORIAMENTE `dvns_search_catalog` e "
    "`dvns_query_dataset` (almeno 1-3 query) per estrarre 2 o 3 indicatori ufficiali certificati su "
    "DoveVannoINostriSoldi che misurano il fenomeno reale toccato dalla legge (convertendo con cura "
    "`amountCents`, `shareOfGdpHundredths`, `basisPoints`, `amountMillionTenths`, popolazione CPT o valori BES).\n"
    "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido con questa struttura esatta:\n"
    "{\n"
    '  "accounting_classification": "<NUOVA_SPESA_NETTA | RIALLOCAZIONE_FONDI_ESISTENTI | RIDUZIONE_ENTRATE_COPERTA | INVARIANZA_PURA | INVARIANZA_CON_RISCHIO_ATTUATIVO | BILANCIO_GENERALE_STATO>",\n'
    '  "annual_profile_mln_eur": {"2023": <float|null>, "2024": <float|null>, "2025": <float|null>, "2026": <float|null>, "2027": <float|null>, "a_decorrere": <float|null>},\n'
    '  "effective_annual_runrate_mln_eur": <float, stima miglior onere annuo a regime o anno principale in mln €, 0.0 se invarianza pura>,\n'
    '  "copertura_mechanism": "<es. riduzione fondi speciali MEF | riallocazione interna | maggiori entrate | invarianza | saldo generale bilancio>",\n'
    '  "copertura_summary_it": "<1-2 frasi chiare in italiano su come viene finanziata la norma secondo il testo Normattiva>",\n'
    '  "invarianza_risk_level": "<BASSO | MEDIO | ALTO>",\n'
    '  "regex_vs_ai_delta_it": "<1-2 frasi puntuali su cosa la lettura semantica corregge o precisa rispetto alla regex grezza>",\n'
    '  "matched_dvns_indicators": [\n'
    '    {"dataset": "<id dataset DVNS>", "indicator_label_it": "<nome chiaro indicatore>", "latest_year": "<anno>", "official_value": "<valore formattato con unità>", "relevance_it": "<1 frase sul legame con la legge>"}\n'
    "  ]\n"
    "}"
)

JURY_SYSTEM_PROMPT = (
    "Sei un componente indipendente di una Giuria Civica di Revisione Legislativa (stile Corte dei Conti / "
    "Ufficio Parlamentare di Bilancio). Valuti in modo rigoroso, apartitico ed empirico una legge della "
    "XIX Legislatura confrontando: (1) lo schieramento di voto in Senato, (2) le clausole finanziarie "
    "certificate su Normattiva e la relativa scomposizione contabile, (3) i dati strutturali e gli "
    "indicatori di impatto civico certificati su DoveVannoINostriSoldi.\n"
    "Rispondi ESCLUSIVAMENTE con un oggetto JSON valido con questa struttura:\n"
    "{\n"
    '  "fiscal_adequacy_score": <float da -2.0 (risorse puramente simboliche o invarianza irrealistica rispetto al problema) a +2.0 (stanziamento strutturale pienamente proporzionato e coperto), con 0.0 = neutro/ordinamentale proporzionato>,\n'
    '  "transparency_score_0_10": <float da 0.0 a 10.0 sulla chiarezza contabile di oneri, coperture e vincoli attuativi>,\n'
    '  "rhetoric_vs_reality_verdict": "<MANOVRA_STRUTTURALE_SISTEMICA | PROPORZIONATA_AI_CONTI | ESPANSIVA_MA_DA_COPRIRE | SIMBOLICA_RISPETTO_AL_COMPARTO | INVARIANZA_CON_INCOGNITA_FUTURA>",\n'
    '  "promise_vs_reality_it": "<2 frasi chiare e accessibili che confrontano la retorica politica (maggioranza vs opposizione) con la scala reale dei conti pubblici>",\n'
    '  "citizen_impact_it": "<1 frase concreta su cosa cambia davvero per i cittadini o i servizi pubblici>"\n'
    "}"
)


def _safe_float(val: Any, default: Optional[float] = None) -> Optional[float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return round(float(val), 2)
    if isinstance(val, str):
        m = re.search(r"-?\d+(?:[.,]\d+)?", val.replace(".", "") if val.count(".") > 1 else val)
        if m:
            try:
                return round(float(m.group(0).replace(",", ".")), 2)
            except ValueError:
                return default
    return default


def build_accounting_user_prompt(record: Dict[str, Any], full_dossier: Dict[str, Any]) -> str:
    """Format the verified Senate + Normattiva + regex record for Stage A (Check #1 + Check #3)."""
    stat = record["statutory_audit"]
    ctx = record["dvns_sector_context"]
    leggi_note = ""
    if record.get("dvns_leggi_match"):
        lm = record["dvns_leggi_match"]
        leggi_note = f"\nDOSSIER DVNS 'LEGGI ALLA PROVA' GIA' NOTO: {lm['dvns_leggi_title']} — {lm['dvns_verified_note']}"

    return (
        f"VOTAZIONE SENATO: {record['votazione_id']} del {record['vote_date']} ({record['ddl_number']})\n"
        f"TITOLO DDL: {record['ddl_title']}\n"
        f"ATTO VIGENTE NORMATTIVA: {stat['act_citation']} ({stat['normattiva_urn']})\n"
        f"ESITO SENATO: Favorevoli {record['chamber_votes']['favorevoli']}, Contrari {record['chamber_votes']['contrari']}, "
        f"Astenuti {record['chamber_votes']['astenuti']} | Pesi partiti (-2..+2): {json.dumps(record['party_weights'])}\n"
        f"ESTRAZIONE REGEX PRELIMINARE: regime={stat['financial_regime']}, importi_mln_eur={stat['extracted_amounts_mln_eur']}, "
        f"max_mln_eur={stat['max_authorization_mln_eur']}, multivigenza={stat.get('multivigenza_note')}\n"
        f"CONTESTO COMPARTO DVNS: COFOG {ctx['cofog_code']} ({ctx['cofog_label']}) = {ctx['italy_sector_spending_bn_eur_2024']} mld €/anno "
        f"({ctx['italy_gdp_pct_2024']}% PIL IT vs {ctx['eu27_gdp_pct_2024']}% UE-27); Missioni OpenBDAP 2026: "
        f"{json.dumps(ctx['openbdap_missions_2026_bn_eur'], ensure_ascii=False)}; Dataset DVNS suggeriti: {ctx['dvns_datasets']}"
        f"{leggi_note}\n\n"
        f"TESTO STATUTARIO CERTIFICATO NORMATTIVA (SHA-256 {stat['sha256_receipt'][:16]}…):\n"
        f"{full_dossier['full_articles_text']}"
    )


def run_accounting_and_dvns_matcher(
    record: Dict[str, Any],
    full_dossier: Dict[str, Any],
    dispatcher: DvnsMcpToolDispatcher,
    *,
    model: str = "anthropic/claude-sonnet-5.5",
    max_tool_rounds: int = 6,
    api_key: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute Stage A: Check #1 (Statutory Accounting Parser) + Check #3 (DVNS-MCP Outcome Matcher)."""
    messages = [
        {"role": "system", "content": ACCOUNTING_AND_MCP_SYSTEM_PROMPT},
        {"role": "user", "content": build_accounting_user_prompt(record, full_dossier)},
    ]
    raw_reply, tool_trace = run_chat_with_optional_mcp(
        model,
        messages,
        dispatcher=dispatcher,
        max_tool_rounds=max_tool_rounds,
        max_tokens=4500,
        api_key=api_key,
        transport_fn=transport_fn,
    )
    parsed = _extract_json_object(raw_reply)

    # Guard against reasoning-token truncation or exhausted tool rounds:
    if (not parsed.get("copertura_summary_it") or not parsed.get("matched_dvns_indicators")) and transport_fn is None:
        # Replay the exact MCP outputs gathered so far in a single clean synthesis turn (`max_tokens=4000`)
        gathered_notes = []
        for tc in tool_trace:
            out_s = dispatcher.execute(tc["tool"], tc["args"])
            gathered_notes.append(f"TOOL {tc['tool']}({json.dumps(tc['args'], ensure_ascii=False)}):\n{out_s[:4500]}")
        synth_user = (
            build_accounting_user_prompt(record, full_dossier)
            + "\n\nDATI GIA' ESTRATTI DAL SERVER MCP DOVEVANNOINOSTRISOLDI:\n"
            + ("\n\n".join(gathered_notes) if gathered_notes else "(Nessun tool output)")
            + "\n\nOra produci SUBITO in modo conciso (massimo 2 frasi per campo testuale) l'oggetto JSON finale completo."
        )
        raw_synth, _ = run_chat_with_optional_mcp(
            model,
            [{"role": "system", "content": ACCOUNTING_AND_MCP_SYSTEM_PROMPT}, {"role": "user", "content": synth_user}],
            dispatcher=None,
            max_tokens=4500,
            api_key=api_key,
        )
        parsed_retry = _extract_json_object(raw_synth)
        if parsed_retry.get("copertura_summary_it"):
            parsed = parsed_retry

    cls = str(parsed.get("accounting_classification") or "").strip().upper()
    if cls not in ACCOUNTING_CLASSIFICATIONS:
        cls = "INVARIANZA_PURA" if record["statutory_audit"]["financial_regime"] == "CLAUSOLA_INVARIANZA" else "NUOVA_SPESA_NETTA"

    raw_prof = parsed.get("annual_profile_mln_eur") if isinstance(parsed.get("annual_profile_mln_eur"), dict) else {}
    profile = {
        yr: _safe_float(raw_prof.get(yr), None)
        for yr in ("2023", "2024", "2025", "2026", "2027", "a_decorrere")
    }
    runrate = _safe_float(parsed.get("effective_annual_runrate_mln_eur"), 0.0) or 0.0
    risk = str(parsed.get("invarianza_risk_level") or "BASSO").strip().upper()
    if risk not in ("BASSO", "MEDIO", "ALTO"):
        risk = "MEDIO"

    raw_inds = parsed.get("matched_dvns_indicators") if isinstance(parsed.get("matched_dvns_indicators"), list) else []
    indicators: List[Dict[str, str]] = []
    for ind in raw_inds[:4]:
        if isinstance(ind, dict):
            indicators.append(
                {
                    "dataset": str(ind.get("dataset") or ""),
                    "indicator_label_it": str(ind.get("indicator_label_it") or ""),
                    "latest_year": str(ind.get("latest_year") or ""),
                    "official_value": str(ind.get("official_value") or ""),
                    "relevance_it": str(ind.get("relevance_it") or ""),
                }
            )

    queried_datasets = sorted(
        {
            str(tc.get("args", {}).get("dataset"))
            for tc in tool_trace
            if tc.get("tool") == "dvns_query_dataset" and tc.get("args", {}).get("dataset")
        }
    )

    return {
        "auditor_model": model,
        "accounting_classification": cls,
        "annual_profile_mln_eur": profile,
        "effective_annual_runrate_mln_eur": runrate,
        "copertura_mechanism": str(parsed.get("copertura_mechanism") or "non specificato"),
        "copertura_summary_it": str(parsed.get("copertura_summary_it") or ""),
        "invarianza_risk_level": risk,
        "regex_vs_ai_delta_it": str(parsed.get("regex_vs_ai_delta_it") or ""),
        "matched_dvns_indicators": indicators,
        "mcp_tool_calls_count": len(tool_trace),
        "mcp_datasets_queried": queried_datasets,
        "mcp_tool_trace": tool_trace,
    }


def build_jury_user_prompt(
    record: Dict[str, Any],
    full_dossier: Dict[str, Any],
    stage_a: Dict[str, Any],
) -> str:
    """Assemble the complete verified dossier passed identically to all 3 Jury LLM families."""
    stat = record["statutory_audit"]
    ctx = record["dvns_sector_context"]
    return (
        f"ATTO LEGISLATIVO: {stat['act_citation']} (Voto Senato {record['votazione_id']} del {record['vote_date']})\n"
        f"TITOLO: {record['ddl_title']}\n"
        f"VOTI SENATO: Favorevoli {record['chamber_votes']['favorevoli']}, Contrari {record['chamber_votes']['contrari']}, "
        f"Astenuti {record['chamber_votes']['astenuti']} | Schieramento partiti (-2..+2): {json.dumps(record['party_weights'])}\n"
        f"CONTABILITA' STATUTARIA VERIFICATA (Normattiva SHA-256 {stat['sha256_receipt'][:16]}…):\n"
        f"- Classificazione contabile: {stage_a['accounting_classification']}\n"
        f"- Profilo annuo (mln €): {json.dumps(stage_a['annual_profile_mln_eur'])}\n"
        f"- Portata annua effettiva stimata: {stage_a['effective_annual_runrate_mln_eur']} mln €/anno\n"
        f"- Meccanismo di copertura: {stage_a['copertura_mechanism']} — {stage_a['copertura_summary_it']}\n"
        f"- Rischio clausola invarianza: {stage_a['invarianza_risk_level']}\n"
        f"- Multivigenza rilevata: {stat.get('multivigenza_note') or 'Nessuna abrogazione successiva'}\n"
        f"CONTI PUBBLICI & INDICATORI CERTIFICATI DOVEVANNOINOSTRISOLDI:\n"
        f"- Comparto COFOG {ctx['cofog_code']} ({ctx['cofog_label']}): {ctx['italy_sector_spending_bn_eur_2024']} mld €/anno "
        f"({ctx['italy_gdp_pct_2024']}% PIL Italia vs {ctx['eu27_gdp_pct_2024']}% media UE-27)\n"
        f"- Indicatori reali estratti via MCP: {json.dumps(stage_a['matched_dvns_indicators'], ensure_ascii=False)}\n\n"
        f"ESTRATTO ARTICOLI NORMATTIVA:\n{full_dossier['full_articles_text'][:4200]}"
    )


def aggregate_jury_verdicts(jury_reviews: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute consensus verdict, mean adequacy/transparency, and inter-model framing divergence."""
    if not jury_reviews:
        return {
            "n_jurors": 0,
            "consensus_verdict": "INVARIANZA_CON_INCOGNITA_FUTURA",
            "consensus_strength": "0/0",
            "unanimous": False,
            "mean_adequacy_score": 0.0,
            "inter_model_spread": 0.0,
            "divergence_level": "BASSA",
            "mean_transparency_score": 0.0,
        }

    scores = [float(r["fiscal_adequacy_score"]) for r in jury_reviews]
    trans = [float(r["transparency_score_0_10"]) for r in jury_reviews]
    verdicts = [str(r["rhetoric_vs_reality_verdict"]) for r in jury_reviews]

    counts = Counter(verdicts)
    top_verdict, top_count = counts.most_common(1)[0]
    n = len(jury_reviews)
    spread = round(max(scores) - min(scores), 2) if len(scores) > 1 else 0.0

    if spread <= 0.45:
        div_lvl = "CONSENSO_STRETTO"
    elif spread <= 0.95:
        div_lvl = "DIVERGENZA_MODERATA"
    else:
        div_lvl = "ALTA_DIVERGENZA_INTERPRETATIVA"

    if top_count == n:
        c_label = f"{top_count}/{n} Unanime"
    elif top_count > n / 2.0:
        c_label = f"{top_count}/{n} Maggioranza"
    elif n == 4 and top_count == 2 and len(counts) == 3:
        c_label = "2/4 Magg. Relativa"
    else:
        c_label = f"{top_count}/{n} Giuria Divisa"

    return {
        "n_jurors": n,
        "consensus_verdict": top_verdict,
        "consensus_strength": c_label,
        "unanimous": top_count == n,
        "mean_adequacy_score": round(statistics.mean(scores), 2),
        "inter_model_spread": spread,
        "divergence_level": div_lvl,
        "mean_transparency_score": round(statistics.mean(trans), 1),
    }


def run_three_llm_civic_jury(
    record: Dict[str, Any],
    full_dossier: Dict[str, Any],
    stage_a: Dict[str, Any],
    *,
    jury_models: Sequence[str] = DEFAULT_JURY_MODELS,
    api_key: Optional[str] = None,
    transport_fn: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Execute Stage B: Check #2 across 3 independent LLM families on OpenRouter."""
    user_prompt = build_jury_user_prompt(record, full_dossier, stage_a)
    messages = [
        {"role": "system", "content": JURY_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    def _call_juror(m_id: str) -> Dict[str, Any]:
        raw, _ = run_chat_with_optional_mcp(
            m_id,
            messages,
            dispatcher=None,
            max_tokens=2800,
            api_key=api_key,
            transport_fn=transport_fn,
        )
        parsed = _extract_json_object(raw)
        if not parsed.get("promise_vs_reality_it") and transport_fn is None:
            raw2, _ = run_chat_with_optional_mcp(
                m_id,
                messages + [{"role": "user", "content": "Sintetizza immediatamente l'oggetto JSON richiesto (massimo 2 frasi per campo)."}],
                dispatcher=None,
                max_tokens=3200,
                api_key=api_key,
            )
            p2 = _extract_json_object(raw2)
            if p2.get("promise_vs_reality_it"):
                parsed = p2
        adeq = _safe_float(parsed.get("fiscal_adequacy_score"), 0.0) or 0.0
        adeq = max(-2.0, min(2.0, adeq))
        tr_sc = _safe_float(parsed.get("transparency_score_0_10"), 6.0) or 6.0
        tr_sc = max(0.0, min(10.0, tr_sc))
        verd = str(parsed.get("rhetoric_vs_reality_verdict") or "").strip().upper()
        if verd not in JURY_VERDICTS:
            verd = "PROPORZIONATA_AI_CONTI"
        return {
            "model": m_id,
            "family": m_id.split("/")[0],
            "fiscal_adequacy_score": round(adeq, 2),
            "transparency_score_0_10": round(tr_sc, 1),
            "rhetoric_vs_reality_verdict": verd,
            "promise_vs_reality_it": str(parsed.get("promise_vs_reality_it") or ""),
            "citizen_impact_it": str(parsed.get("citizen_impact_it") or ""),
        }

    reviews_by_model: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(4, len(jury_models))) as pool:
        futs = {pool.submit(_call_juror, m): m for m in jury_models}
        for fut in as_completed(futs):
            m = futs[fut]
            reviews_by_model[m] = fut.result()

    ordered_reviews = [reviews_by_model[m] for m in jury_models]
    summary = aggregate_jury_verdicts(ordered_reviews)
    return {
        "summary": summary,
        "jurors": ordered_reviews,
    }


def render_law_intelligence_svg(audited_laws: Sequence[Dict[str, Any]], out_path: Path) -> None:
    """Render an annotated SVG chart of the 3-LLM Civic Audit Jury across the 12 flagship laws."""
    width = 1060
    row_h = 44
    top_pad = 112
    bot_pad = 64
    height = top_pad + len(audited_laws) * row_h + bot_pad

    # Plot coordinate helper for adequacy score [-2.0 .. +2.0] -> x in [390 .. 830]
    x_min, x_max = 390.0, 830.0
    x_zero = (x_min + x_max) / 2.0

    def sx(val: float) -> float:
        clamped = max(-2.0, min(2.0, val))
        return x_min + ((clamped + 2.0) / 4.0) * (x_max - x_min)

    fam_colors = {
        "anthropic": "#d97706",  # amber
        "openai": "#10b981",     # emerald
        "google": "#3b82f6",     # blue
        "x-ai": "#ec4899",       # pink/magenta
    }

    lines: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" font-family="Inter, -apple-system, BlinkMacSystemFont, sans-serif">',
        f'  <rect width="{width}" height="{height}" fill="#0f172a" rx="12"/>',
        '  <text x="28" y="36" fill="#f8fafc" font-size="18" font-weight="700">Giuria AI Multiclasse (4 Famiglie LLM via OpenRouter) sulle 18 Leggi e Decreti della XIX Legislatura (2023–2026)</text>',
        '  <text x="28" y="58" fill="#94a3b8" font-size="12">Adeguatezza finanziaria rispetto ai conti reali DVNS (-2 = simbolica / invarianza critica · 0 = proporzionata · +2 = strutturale coperta) e spread tra modelli</text>',
        # Legend
        '  <circle cx="385" cy="82" r="5.5" fill="#d97706"/><text x="395" y="86" fill="#cbd5e1" font-size="11" font-weight="600">Claude Sonnet 5.5</text>',
        '  <circle cx="515" cy="82" r="5.5" fill="#10b981"/><text x="525" y="86" fill="#cbd5e1" font-size="11" font-weight="600">GPT-6.3 Astra</text>',
        '  <circle cx="622" cy="82" r="5.5" fill="#3b82f6"/><text x="632" y="86" fill="#cbd5e1" font-size="11" font-weight="600">Gemini 4 Argon</text>',
        '  <circle cx="742" cy="82" r="5.5" fill="#ec4899"/><text x="752" y="86" fill="#cbd5e1" font-size="11" font-weight="600">Grok 4.7</text>',
        '  <rect x="815" y="77" width="10" height="10" rx="2" fill="#f8fafc"/><text x="829" y="86" fill="#f8fafc" font-size="11" font-weight="700">Media</text>',
        '  <text x="895" y="86" fill="#94a3b8" font-size="11" font-weight="700">Consenso &amp; Spread</text>',
    ]

    # Vertical gridlines for -2, -1, 0, +1, +2
    for tick, lbl in [(-2.0, "-2.0"), (-1.0, "-1.0"), (0.0, "0.0"), (1.0, "+1.0"), (2.0, "+2.0")]:
        tx = sx(tick)
        stroke = "#475569" if tick == 0.0 else "#1e293b"
        dash = "" if tick == 0.0 else ' stroke-dasharray="3,3"'
        lines.append(f'  <line x1="{tx:.1f}" y1="{top_pad - 14}" x2="{tx:.1f}" y2="{height - bot_pad + 8}" stroke="{stroke}" stroke-width="1.2"{dash}/>')
        lines.append(f'  <text x="{tx:.1f}" y="{height - bot_pad + 26}" fill="#94a3b8" font-size="11" text-anchor="middle">{lbl}</text>')

    lines.append(f'  <text x="{sx(-1.45):.1f}" y="{height - 16}" fill="#f43f5e" font-size="11" text-anchor="middle">← Risorse simboliche / Invarianza a rischio</text>')
    lines.append(f'  <text x="{sx(1.45):.1f}" y="{height - 16}" fill="#10b981" font-size="11" text-anchor="middle">Copertura strutturale proporzionata →</text>')

    for idx, row in enumerate(audited_laws):
        cy = top_pad + idx * row_h + 18
        if idx % 2 == 0:
            lines.append(f'  <rect x="18" y="{cy - 20}" width="{width - 36}" height="{row_h - 4}" rx="6" fill="#1e293b" opacity="0.55"/>')

        cit = html_lib.escape(str(row["act_citation"])[:48])
        cls_tag = html_lib.escape(str(row["stage_a_accounting"]["accounting_classification"]).replace("_", " "))
        lines.append(f'  <text x="28" y="{cy - 2}" fill="#f8fafc" font-size="12" font-weight="600">{cit}</text>')
        lines.append(f'  <text x="28" y="{cy + 13}" fill="#94a3b8" font-size="10">{row["votazione_id"]} · {cls_tag}</text>')

        jurors = row["stage_b_jury"]["jurors"]
        j_scores = [float(j["fiscal_adequacy_score"]) for j in jurors]
        x_lo, x_hi = sx(min(j_scores)), sx(max(j_scores))
        lines.append(f'  <line x1="{x_lo:.1f}" y1="{cy:.1f}" x2="{x_hi:.1f}" y2="{cy:.1f}" stroke="#64748b" stroke-width="3" stroke-linecap="round"/>')

        for j in jurors:
            jx = sx(float(j["fiscal_adequacy_score"]))
            col = fam_colors.get(j["family"], "#e2e8f0")
            lines.append(f'  <circle cx="{jx:.1f}" cy="{cy:.1f}" r="5.5" fill="{col}" stroke="#0f172a" stroke-width="1.2"/>')

        mean_v = float(row["stage_b_jury"]["summary"]["mean_adequacy_score"])
        mx = sx(mean_v)
        lines.append(f'  <rect x="{mx - 4.5:.1f}" y="{cy - 4.5:.1f}" width="9" height="9" rx="2" fill="#f8fafc" stroke="#0f172a" stroke-width="1.2"/>')

        summ = row["stage_b_jury"]["summary"]
        sp = float(summ["inter_model_spread"])
        sp_col = "#10b981" if sp <= 0.45 else ("#f59e0b" if sp <= 0.95 else "#f43f5e")
        c_txt = html_lib.escape(f'{summ["consensus_strength"]} (Δ={sp:.2f})')
        lines.append(f'  <text x="852" y="{cy - 1}" fill="{sp_col}" font-size="11" font-weight="700">{c_txt}</text>')
        lines.append(f'  <text x="852" y="{cy + 13}" fill="#cbd5e1" font-size="10">Media {mean_v:+.2f} · Trasp. {summ["mean_transparency_score"]:.1f}/10</text>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
