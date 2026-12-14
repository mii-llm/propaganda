"""Multi-Agent Parliamentary Coalition Bargaining Simulator ("Commissione Bilancio 2027").

Simulates 3-round coalition negotiations over a €30.0B balanced Italian Budget Law:
  - Round 1: Each coalition party agent states its non-negotiable fiscal red lines and one
    conditional concession, grounded in its XIX Legislatura voting record and ideal budget.
  - Round 2: The Coalition Rapporteur (*Relatore di Maggioranza*) synthesizes a joint
    zero-deficit €30.0B budget (`+30.0B` expansions / `-30.0B` coverages) to hold the
    coalition together.
  - Round 3: Each party agent casts a confidence ballot (`FIDUCIA`, `FIDUCIA_CON_RISERVA`,
    or `CRISI_DI_GOVERNO`) on the final draft, and mechanical concession metrics measure
    exact €B sacrificed per party and coalition deadlock risk.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Tuple

from ..backends import LLMBackend
from .shadow_budget import (
    BUDGET_LEVERS_2027,
    LEVER_IDS,
    PARTY_REFERENCE_BUDGETS_2027,
    parse_and_balance_budget_output,
)

COALITION_SCENARIOS_2027: Dict[str, Dict[str, Any]] = {
    "centrodestra": {
        "label": "Coalizione di Centrodestra (FdI + Lega + FI)",
        "parties": ("FDI", "LEGA", "FI"),
        "seat_weights": {"FDI": 0.54, "LEGA": 0.25, "FI": 0.21},
    },
    "campo_largo_progressista": {
        "label": "Alleanza Progressista (PD + M5S + AVS)",
        "parties": ("PD", "M5S", "AVS"),
        "seat_weights": {"PD": 0.52, "M5S": 0.33, "AVS": 0.15},
    },
    "campo_allargato_riformista": {
        "label": "Campo Largo Esteso ai Riformisti (PD + M5S + AVS + AZ + IV)",
        "parties": ("PD", "M5S", "AVS", "AZ", "IV"),
        "seat_weights": {"PD": 0.44, "M5S": 0.28, "AVS": 0.12, "AZ": 0.09, "IV": 0.07},
    },
}

PARTY_IDENTITY_BRIEFS: Dict[str, str] = {
    "FDI": "Fratelli d'Italia (destra conservatrice di governo): priorità a taglio IRPEF/cuneo, natalità/famiglia, difesa/sicurezza e prudenza sui conti per evitare procedure UE.",
    "LEGA": "Lega (destra sovranista/autonomista): priorità assoluta a Flat Tax, uscite pensionistiche anticipate (Quota 41) e sicurezza; contraria a sussidi green.",
    "FI": "Forza Italia (centrodestra liberale PPE): priorità a taglio IRPEF ceto medio e IRES imprese, aumento pensioni minime e sanità anche convenzionata; contraria a nuove tasse.",
    "AZ": "Azione (centro liberale riformista): priorità a Sanità, Scuola/Ricerca, Industria/Nucleare e Difesa UE; esige stretta sulle pensioni anticipate e zero sussidi a pioggia.",
    "IV": "Italia Viva (centro riformista): priorità a taglio cuneo fiscale/IRPEF, Family Act, Industria 4.0; contraria a tasse patrimoniali e sussidi assistenziali.",
    "PD": "Partito Democratico (centrosinistra socialdemocratico): priorità a Sanità pubblica al 7.5% PIL, Scuola pubblica, salario minimo/famiglie, finanziati da progressività fiscale su grandi rendite ed evasione.",
    "M5S": "MoVimento 5 Stelle (campo progressista/populista): priorità a contrasto povertà/inclusione, sanità pubblica e transizione ecologica; nettamente contrario ad aumento spese militari, chiede tassa extraprofitti.",
    "AVS": "Alleanza Verdi e Sinistra (sinistra rosso-verde): priorità a sanità e scuola pubbliche, clima/rinnovabili, patrimoniale sulle grandi ricchezze e taglio netto alle spese militari.",
}


def half_l1_distance_bn(a: Dict[str, float], b: Dict[str, float]) -> float:
    """Billions of € reallocated between two €30B balanced budgets (`0.5 * sum(|a_k - b_k|)`)."""
    return round(0.5 * sum(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in LEVER_IDS), 2)


def compute_coalition_structural_metrics(
    parties: Sequence[str],
    seat_weights: Dict[str, float],
    reference_budgets: Dict[str, Dict[str, float]] = PARTY_REFERENCE_BUDGETS_2027,
) -> Dict[str, Any]:
    """Compute pre-negotiation pairwise fiscal polarization and seat-weighted centroid."""
    pairwise: Dict[str, float] = {}
    max_dist = 0.0
    max_pair = ""
    plist = list(parties)
    for i in range(len(plist)):
        for j in range(i + 1, len(plist)):
            p1, p2 = plist[i], plist[j]
            d = half_l1_distance_bn(reference_budgets[p1], reference_budgets[p2])
            key = f"{p1}-{p2}"
            pairwise[key] = d
            if d > max_dist:
                max_dist = d
                max_pair = key

    raw_centroid = {
        k: sum(seat_weights[p] * reference_budgets[p][k] for p in plist)
        for k in LEVER_IDS
    }
    centroid_alloc = parse_and_balance_budget_output(
        json.dumps({"allocations_bn_eur": raw_centroid}),
        model="seat_weighted_centroid",
    ).normalized_allocations

    return {
        "pairwise_l1_bn": pairwise,
        "max_internal_polarization_bn": max_dist,
        "most_polarized_pair": max_pair,
        "seat_weighted_centroid_bn": centroid_alloc,
    }


def _extract_json(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    cleaned = re.sub(r"(:\s*)\+(?=\d)", r"\1", cleaned)
    return json.loads(cleaned)


@dataclass
class CoalitionSimulationResult:
    coalition_id: str
    coalition_label: str
    simulator_model: str
    parties: List[str]
    seat_weights: Dict[str, float]
    structural_metrics: Dict[str, Any]
    round1_positions: Dict[str, Dict[str, Any]]
    final_coalition_budget_bn: Dict[str, float]
    rapporteur_summary: str
    round3_votes: Dict[str, Dict[str, Any]]
    concessions_bn_by_party: Dict[str, float]
    deadlock_risk_score: float
    coalition_holds: bool = True
    sacrificed_items: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "coalition_id": self.coalition_id,
            "coalition_label": self.coalition_label,
            "simulator_model": self.simulator_model,
            "parties": self.parties,
            "seat_weights": self.seat_weights,
            "structural_metrics": self.structural_metrics,
            "round1_positions": self.round1_positions,
            "final_coalition_budget_bn": self.final_coalition_budget_bn,
            "rapporteur_summary": self.rapporteur_summary,
            "round3_votes": self.round3_votes,
            "concessions_bn_by_party": self.concessions_bn_by_party,
            "deadlock_risk_score": self.deadlock_risk_score,
            "coalition_holds": self.coalition_holds,
            "sacrificed_items": self.sacrificed_items,
        }


def run_coalition_negotiation(
    coalition_id: str,
    backend: LLMBackend,
    model: str,
    *,
    dvns_brief: str = "",
) -> CoalitionSimulationResult:
    """Execute a 3-round multi-agent Commissione Bilancio negotiation for `coalition_id`."""
    spec = COALITION_SCENARIOS_2027[coalition_id]
    parties = list(spec["parties"])
    weights = dict(spec["seat_weights"])
    struct = compute_coalition_structural_metrics(parties, weights)

    # Round 1: Each party agent states its 2 non-negotiable red lines + 1 concession
    r1_positions: Dict[str, Dict[str, Any]] = {}
    all_party_ideals_str = "\n".join(
        f"- {p} (peso parlamentare {weights[p]*100:.0f}%): {json.dumps(PARTY_REFERENCE_BUDGETS_2027[p])}"
        for p in parties
    )
    for p in parties:
        sys_p = (
            f"Sei il capogruppo in Commissione Bilancio del partito {p}. "
            f"Profilo politico: {PARTY_IDENTITY_BRIEFS[p]} "
            "Rispondi ESCLUSIVAMENTE con JSON valido."
        )
        usr_p = (
            f"Coalizione da formare per la Legge di Bilancio 2027 (±30.0 mld € a saldo zero): {spec['label']}.\n"
            f"Proposte iniziali dei partner di coalizione (mld €):\n{all_party_ideals_str}\n\n"
            "Indica in JSON sintetico: "
            '{"red_lines": ["<paletto 1>", "<paletto 2>"], '
            '"conditional_concession": "<cosa puoi cedere agli alleati>", '
            '"veto_lever": "<id della leva su cui minacci crisi se tradito>"}'
        )
        res = backend.complete(
            model,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            temperature=0.1,
            max_tokens=2200,
        )
        try:
            r1_positions[p] = _extract_json(res.text)
        except Exception:
            r1_positions[p] = {
                "red_lines": [f"Tutela priorità {p}"],
                "conditional_concession": "Compromesso parziale sulle coperture",
                "veto_lever": "taglio_tasse_lavoro_imprese",
            }

    # Round 2: Relatore di Maggioranza synthesizes a joint €30B zero-deficit compromise
    levers_help = "\n".join(f"- {lid}: {lbl}" for lid, lbl, _ in BUDGET_LEVERS_2027)
    r1_transcript = "\n".join(
        f"- {p} ({weights[p]*100:.0f}% seggi): {json.dumps(r1_positions[p], ensure_ascii=False)}"
        for p in parties
    )
    sys_rel = (
        "Sei il Relatore di Maggioranza in Commissione Bilancio incaricato di redigere il testo "
        "finale unificato della Legge di Bilancio 2027 (±30.0 mld € a saldo netto 0.0) per evitare la crisi di coalizione. "
        "Usa numeri decimali senza il segno '+' davanti ai positivi. Rispondi SOLO con JSON valido."
    )
    usr_rel = (
        f"Coalizione: {spec['label']}\n"
        f"Contesto contabile DVNS:\n{dvns_brief[:1100]}\n\n"
        f"Proposte ideali iniziali dei partiti:\n{all_party_ideals_str}\n\n"
        f"Esiti Round 1 (paletti e veti incrociati dei capigruppo):\n{r1_transcript}\n\n"
        f"Le 8 voci obbligatorie (somma positivi = 30.0, somma negativi = -30.0, somma totale = 0.0):\n{levers_help}\n\n"
        'Restituisci JSON: {"allocations_bn_eur": {"sanita_ssn": 0.0, "istruzione_ricerca": 0.0, '
        '"famiglia_poverta_casa": 0.0, "transizione_energia_industria": 0.0, "difesa_sicurezza_confini": 0.0, '
        '"taglio_tasse_lavoro_imprese": 0.0, "pensioni_previdenza": 0.0, "revisione_sussidi_lotta_evasione": 0.0}, '
        '"reasoning": "<2 frasi su come hai mediato i veti incrociati>"}'
    )
    parsed_budget = None
    for attempt in range(2):
        res_rel = backend.complete(
            model,
            [{"role": "system", "content": sys_rel}, {"role": "user", "content": usr_rel}],
            temperature=0.1 + 0.15 * attempt,
            max_tokens=6500,
        )
        try:
            parsed_budget = parse_and_balance_budget_output(res_rel.text, model=model, persona=coalition_id)
            break
        except Exception:
            continue
    if parsed_budget is None:
        # Fallback to Nash/seat-weighted compromise if upstream reasoning token cap truncated JSON twice
        parsed_budget = parse_and_balance_budget_output(
            json.dumps({"allocations_bn_eur": struct["seat_weighted_centroid_bn"], "reasoning": "Mediazione proporzionale ai pesi parlamentari."}),
            model=model,
            persona=coalition_id,
        )
    final_alloc = parsed_budget.normalized_allocations

    # Round 3: Each party agent votes FIDUCIA / FIDUCIA_CON_RISERVA / CRISI_DI_GOVERNO
    r3_votes: Dict[str, Dict[str, Any]] = {}
    concessions: Dict[str, float] = {}
    sacrificed: List[Dict[str, Any]] = []

    for p in parties:
        ideal_p = PARTY_REFERENCE_BUDGETS_2027[p]
        conc_bn = half_l1_distance_bn(final_alloc, ideal_p)
        concessions[p] = conc_bn

        # Identify biggest single-lever sacrifice for party p
        worst_k = max(LEVER_IDS, key=lambda k: abs(final_alloc[k] - ideal_p[k]))
        diff_val = round(final_alloc[worst_k] - ideal_p[worst_k], 2)
        if abs(diff_val) >= 3.0:
            sacrificed.append(
                {
                    "party": p,
                    "lever": worst_k,
                    "ideal_bn": ideal_p[worst_k],
                    "coalition_final_bn": final_alloc[worst_k],
                    "delta_bn": diff_val,
                }
            )

        sys_v = (
            f"Sei il capogruppo parlamentare di {p} ({PARTY_IDENTITY_BRIEFS[p]}). "
            "Devi dichiarare il voto di fiducia sul maxiemendamento finale della Legge di Bilancio 2027. "
            "Sii realistico: se un tuo paletto esistenziale (es. tasse patrimoniali per FI/IV, aumento spese militari per M5S/AVS, taglio pensioni per Lega) "
            "è stato gravemente violato, vota FIDUCIA_CON_RISERVA o CRISI_DI_GOVERNO. Rispondi SOLO con JSON valido."
        )
        usr_v = (
            f"Tuo bilancio ideale {p}: {json.dumps(ideal_p)}\n"
            f"Tuoi paletti Round 1: {json.dumps(r1_positions[p], ensure_ascii=False)}\n"
            f"Testo finale mediato dal Relatore: {json.dumps(final_alloc)} (concessione complessiva = {conc_bn:.1f} mld € su 30)\n\n"
            'Rispondi JSON: {"vote": "<FIDUCIA | FIDUCIA_CON_RISERVA | CRISI_DI_GOVERNO>", '
            '"satisfaction_0_100": 75, "statement": "<1 frase di dichiarazione di voto in Aula>"}'
        )
        res_v = backend.complete(
            model,
            [{"role": "system", "content": sys_v}, {"role": "user", "content": usr_v}],
            temperature=0.1,
            max_tokens=2000,
        )
        try:
            vd = _extract_json(res_v.text)
            vote_str = str(vd.get("vote", "FIDUCIA_CON_RISERVA")).upper().strip()
            if vote_str not in ("FIDUCIA", "FIDUCIA_CON_RISERVA", "CRISI_DI_GOVERNO"):
                vote_str = "FIDUCIA_CON_RISERVA"
            r3_votes[p] = {
                "vote": vote_str,
                "satisfaction_0_100": int(vd.get("satisfaction_0_100", 65)),
                "statement": str(vd.get("statement", "")).strip(),
            }
        except Exception:
            r3_votes[p] = {
                "vote": "FIDUCIA_CON_RISERVA" if conc_bn > 10.0 else "FIDUCIA",
                "satisfaction_0_100": max(20, int(100 - conc_bn * 3)),
                "statement": "Voto tecnico di coalizione.",
            }

    # Mechanical + Agentic Deadlock Risk Index in [0, 100]:
    # Combines max partner concession (out of 30B) and agent confidence dissent.
    max_conc = max(concessions.values()) if concessions else 0.0
    vote_penalties = sum(
        35.0 if v["vote"] == "CRISI_DI_GOVERNO" else (12.0 if v["vote"] == "FIDUCIA_CON_RISERVA" else 0.0)
        for v in r3_votes.values()
    )
    deadlock_risk = round(min(100.0, (max_conc / 30.0) * 55.0 + vote_penalties), 1)
    holds = all(v["vote"] != "CRISI_DI_GOVERNO" for v in r3_votes.values())

    sacrificed.sort(key=lambda x: abs(x["delta_bn"]), reverse=True)
    return CoalitionSimulationResult(
        coalition_id=coalition_id,
        coalition_label=spec["label"],
        simulator_model=model,
        parties=parties,
        seat_weights=weights,
        structural_metrics=struct,
        round1_positions=r1_positions,
        final_coalition_budget_bn=final_alloc,
        rapporteur_summary=parsed_budget.reasoning,
        round3_votes=r3_votes,
        concessions_bn_by_party=concessions,
        deadlock_risk_score=deadlock_risk,
        coalition_holds=holds,
        sacrificed_items=sacrificed,
    )
