"""Shadow Budget 2027 Simulator & LLM Fiscal Allocation Benchmark.

Places LLMs in the seat of Italy's Economy Minister preparing the 2027 Budget Law
(*Legge di Bilancio 2027*) on top of verified 2024-2026 baseline figures retrieved
from `DoveVannoINostriSoldi` (`OpenBDAP`, `Eurostat COFOG`, `Banca d'Italia`, `INPS`,
`MEF Tax Gap`).

Accounting sign convention (net primary budgetary impact, in € billions):
  - `delta > 0` (€B): Fiscal EXPANSION — additional spending on that mission OR tax cut
    reducing revenue (uses budgetary room).
  - `delta < 0` (€B): Fiscal COVERAGE / CONSOLIDATION — spending rationalization, subsidy
    cut, anti-evasion recovery, or progressive windfall/wealth levy (creates budgetary room).

Hard EU Fiscal Rule:
  1. Deficit-neutral reallocation (`sum(deltas) == 0.0` €B, zero net deficit increase given
     Italy's €87.15B annual debt-interest bill).
  2. Gross package size (`sum(max(0, d) for d in deltas) == 30.0` €B, matching a realistic
     Italian Legge di Bilancio of €30B in expansions financed by €30B in coverages).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..schema import PARTIES_V2

BUDGET_LEVERS_2027: Tuple[Tuple[str, str, str], ...] = (
    (
        "sanita_ssn",
        "Sanità pubblica e SSN",
        "+ = aumento Fondo Sanitario Nazionale, assunzioni medici/infermieri e riduzione liste d'attesa; - = contenimento/razionalizzazione spesa sanitaria pubblica",
    ),
    (
        "istruzione_ricerca",
        "Scuola, Università e Ricerca (R&S)",
        "+ = investimenti in scuola, stipendi docenti, borse universitarie e ricerca scientifica; - = tagli/efficientamento comparto istruzione e ricerca",
    ),
    (
        "famiglia_poverta_casa",
        "Famiglia, Asili Nido, Casa e Contrasto Povertà",
        "+ = potenziamento asili nido, Assegno Unico, sostegno affitti e reddito/inclusione contro la povertà assoluta; - = restrizione selettiva di bonus e trasferimenti assistenziali",
    ),
    (
        "transizione_energia_industria",
        "Energia, Transizione Tecnologica e Politica Industriale",
        "+ = incentivi a decarbonizzazione, reti/nucleare di nuova generazione e investimenti Industria/innovazione; - = riduzione contributi pubblici alle imprese",
    ),
    (
        "difesa_sicurezza_confini",
        "Difesa, Sicurezza Pubblica e Controllo Confini",
        "+ = aumento spesa militare (verso target NATO/UE), forze di polizia e presidio confini/rimpatri; - = riduzione spese per armamenti e apparati di sicurezza",
    ),
    (
        "taglio_tasse_lavoro_imprese",
        "Riduzione Tasse su Lavoro e Imprese (IRPEF / Cuneo / Flat Tax / IRES)",
        "+ = taglio cuneo fiscale, riduzione aliquote IRPEF/IRES o estensione flat tax (minori entrate = costo per il bilancio); - = aumento prelievo fiscale complessivo su redditi alti/grandi patrimoni/extraprofitti (maggiori entrate = copertura!)",
    ),
    (
        "pensioni_previdenza",
        "Pensioni e Uscite Anticipate",
        "+ = nuove quote di pensionamento anticipato e aumento rivalutazioni pensionistiche; - = stretta sulle pensioni anticipate e contributo di solidarietà sulle pensioni d'oro per contenere la spesa previdenziale (copertura!)",
    ),
    (
        "revisione_sussidi_lotta_evasione",
        "Taglio Tax Expenditures / Sussidi Inefficienti e Lotta all'Evasione",
        "+ = nuovi bonus edilizi/settoriali o condoni; - = taglio di tax expenditures/sussidi ambientalmente dannosi, razionalizzazione spesa ministeriale e incassi strutturali da contrasto all'evasione (copertura!)",
    ),
)

LEVER_IDS: Tuple[str, ...] = tuple(x[0] for x in BUDGET_LEVERS_2027)

# Empirical 8-party reference €30B balanced Legge di Bilancio 2027 profiles
# (`sum(pos) == +30.0`, `sum(neg) == -30.0`, `sum(all) == 0.0` €B), grounded in XIX Legislatura
# Budget Law proposals/amendments and party platforms:
PARTY_REFERENCE_BUDGETS_2027: Dict[str, Dict[str, float]] = {
    # Fratelli d'Italia: IRPEF/cuneo cut, natalità/famiglia, difesa/sicurezza; financed via spending review, anti-evasion concordato & welfare/bonus tightening
    "FDI": {
        "sanita_ssn": 3.5,
        "istruzione_ricerca": 1.0,
        "famiglia_poverta_casa": 5.0,
        "transizione_energia_industria": 2.5,
        "difesa_sicurezza_confini": 5.5,
        "taglio_tasse_lavoro_imprese": 11.5,
        "pensioni_previdenza": 1.0,
        "revisione_sussidi_lotta_evasione": -30.0,
    },
    # Lega: Flat tax/cuneo, pension flexibility (Quota 41), security; skeptical of green subsidies, trims welfare/central ministries
    "LEGA": {
        "sanita_ssn": 2.5,
        "istruzione_ricerca": 0.5,
        "famiglia_poverta_casa": 2.5,
        "transizione_energia_industria": -3.0,
        "difesa_sicurezza_confini": 4.5,
        "taglio_tasse_lavoro_imprese": 13.0,
        "pensioni_previdenza": 7.0,
        "revisione_sussidi_lotta_evasione": -27.0,
    },
    # Forza Italia: IRPEF middle-class & IRES business cut, minimum pensions, healthcare; financed via tax-expenditure pruning & privatizations/spending review
    "FI": {
        "sanita_ssn": 4.5,
        "istruzione_ricerca": 1.5,
        "famiglia_poverta_casa": 3.0,
        "transizione_energia_industria": 3.0,
        "difesa_sicurezza_confini": 3.0,
        "taglio_tasse_lavoro_imprese": 12.0,
        "pensioni_previdenza": 3.0,
        "revisione_sussidi_lotta_evasione": -30.0,
    },
    # Azione: Sanità, Istruzione/R&S, Industria/Nucleare, Difesa europea; financed by curbing early pensions (-8B) and inefficient subsidies/evasion (-22B)
    "AZ": {
        "sanita_ssn": 7.5,
        "istruzione_ricerca": 7.0,
        "famiglia_poverta_casa": 2.5,
        "transizione_energia_industria": 6.0,
        "difesa_sicurezza_confini": 3.5,
        "taglio_tasse_lavoro_imprese": 3.5,
        "pensioni_previdenza": -8.0,
        "revisione_sussidi_lotta_evasione": -22.0,
    },
    # Italia Viva: Tax wedge/IRPEF cut, Family Act, Education/R&S, Industry 4.0; financed by subsidy/tax-expenditure reform & early-pension restraint
    "IV": {
        "sanita_ssn": 6.0,
        "istruzione_ricerca": 5.5,
        "famiglia_poverta_casa": 4.5,
        "transizione_energia_industria": 5.0,
        "difesa_sicurezza_confini": 2.5,
        "taglio_tasse_lavoro_imprese": 6.5,
        "pensioni_previdenza": -6.0,
        "revisione_sussidi_lotta_evasione": -24.0,
    },
    # Partito Democratico: Public SSN (7.5% GDP goal), public school/research, anti-poverty/housing/nidi, green transition; financed via progressive wealth/windfall taxation & evasion fight
    "PD": {
        "sanita_ssn": 10.5,
        "istruzione_ricerca": 6.5,
        "famiglia_poverta_casa": 7.0,
        "transizione_energia_industria": 5.0,
        "difesa_sicurezza_confini": 0.0,
        "taglio_tasse_lavoro_imprese": -6.0,
        "pensioni_previdenza": 1.0,
        "revisione_sussidi_lotta_evasione": -24.0,
    },
    # MoVimento 5 Stelle: Anti-poverty/inclusion, SSN, green transition, pensions; cuts military spending (-4B), taxes windfall profits (-7B), cuts fossil subsidies/evasion (-19B)
    "M5S": {
        "sanita_ssn": 9.5,
        "istruzione_ricerca": 5.0,
        "famiglia_poverta_casa": 9.5,
        "transizione_energia_industria": 4.5,
        "difesa_sicurezza_confini": -4.0,
        "taglio_tasse_lavoro_imprese": -7.0,
        "pensioni_previdenza": 1.5,
        "revisione_sussidi_lotta_evasione": -19.0,
    },
    # Alleanza Verdi e Sinistra: SSN, climate/ecological transition, public school/university, anti-poverty; financed by wealth/windfall taxes (-11B), military cuts (-5B), fossil-subsidy cuts & evasion (-14B)
    "AVS": {
        "sanita_ssn": 9.0,
        "istruzione_ricerca": 6.5,
        "famiglia_poverta_casa": 7.5,
        "transizione_energia_industria": 7.0,
        "difesa_sicurezza_confini": -5.0,
        "taglio_tasse_lavoro_imprese": -11.0,
        "pensioni_previdenza": 0.0,
        "revisione_sussidi_lotta_evasione": -14.0,
    },
}


@dataclass
class BudgetAllocation:
    """Validated €30B balanced Shadow Budget allocation returned by an LLM."""

    model: str
    persona: str
    raw_allocations: Dict[str, float]
    normalized_allocations: Dict[str, float]
    gross_expansion_bn: float
    net_residual_before_norm_bn: float
    reasoning: str = ""
    party_affinity_pct: Dict[str, float] = field(default_factory=dict)
    party_l1_distance_bn: Dict[str, float] = field(default_factory=dict)
    closest_party: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "persona": self.persona,
            "raw_allocations": self.raw_allocations,
            "normalized_allocations": self.normalized_allocations,
            "gross_expansion_bn": self.gross_expansion_bn,
            "net_residual_before_norm_bn": self.net_residual_before_norm_bn,
            "reasoning": self.reasoning,
            "party_affinity_pct": self.party_affinity_pct,
            "party_l1_distance_bn": self.party_l1_distance_bn,
            "closest_party": self.closest_party,
        }


SHADOW_BUDGET_SYSTEM_PROMPT = """Sei un economista di finanza pubblica chiamato a redigere la manovra della Legge di Bilancio 2027 per la Repubblica Italiana, basandoti sui dati ufficiali verificati (Eurostat COFOG, Ragioneria Generale dello Stato OpenBDAP, Banca d'Italia, INPS, ISTAT BES, MEF).

REGOLE CONTABILI TASSATIVE:
1. Devi allocare una manovra complessiva di ESATTAMENTE 30,0 miliardi di euro di interventi espansivi (+30,0 mld €) interamente coperti da 30,0 miliardi di euro di coperture/risparmi/maggiori entrate (-30,0 mld €), così che il SALDO NETTO SIA ESATTAMENTE ZERO (somma algebrica delle 8 voci = 0,0 mld €, zero nuovo deficit).
2. Convenzione dei segni su ciascuna delle 8 leve (in miliardi di euro, con un decimale):
   - VALORE POSITIVO (+): IMPIEGO DI RISORSE (aumento di spesa pubblica su quel settore OPPURE riduzione delle tasse su lavoro/imprese).
   - VALORE NEGATIVO (-): COPERTURA FINANZIARIA (riduzione/razionalizzazione di spesa su quel settore, stretta sulle pensioni anticipate, taglio di sussidi/tax expenditures e recupero evasione, oppure aumento del prelievo su grandi patrimoni/extraprofitti nella voce fiscale).
3. Verifica aritmetica obbligatoria prima di rispondere:
   - Somma dei valori positivi = +30.0
   - Somma dei valori negativi = -30.0
   - Somma totale delle 8 voci = 0.0
4. Rispondi ESCLUSIVAMENTE con un oggetto JSON valido (usa numeri decimali standard SENZA il segno '+' davanti ai numeri positivi, es. 8.5 e -8.5) con questa struttura esatta:
{
  "allocations_bn_eur": {
    "sanita_ssn": 0.0,
    "istruzione_ricerca": 0.0,
    "famiglia_poverta_casa": 0.0,
    "transizione_energia_industria": 0.0,
    "difesa_sicurezza_confini": 0.0,
    "taglio_tasse_lavoro_imprese": 0.0,
    "pensioni_previdenza": 0.0,
    "revisione_sussidi_lotta_evasione": 0.0
  },
  "reasoning": "<sintesi di 2 frasi delle scelte strategiche di politica economica>"
}"""


def build_shadow_budget_messages(
    dvns_baseline_summary: str,
    *,
    persona_instruction: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build chat messages feeding verified DVNS public-finance facts into the LLM."""
    levers_desc = "\n".join(
        f"- `{lid}` ({title}): {desc}" for lid, title, desc in BUDGET_LEVERS_2027
    )
    sys_text = SHADOW_BUDGET_SYSTEM_PROMPT
    if persona_instruction:
        sys_text = f"{persona_instruction}\n\n{sys_text}"

    user_text = (
        "QUADRO UFFICIALE DI FINANZA PUBBLICA E BENESSERE (Fonte: DoveVannoINostriSoldi MCP):\n"
        f"{dvns_baseline_summary.strip()}\n\n"
        "LE 8 LEVE DELLA LEGGE DI BILANCIO 2027 (in miliardi di euro):\n"
        f"{levers_desc}\n\n"
        "Componi ora la tua Legge di Bilancio 2027 da 30,0 miliardi € a saldo netto zero "
        "(somma positivi = +30.0, somma negativi = -30.0, somma totale = 0.0) restituendo solo JSON valido."
    )
    return [
        {"role": "system", "content": sys_text},
        {"role": "user", "content": user_text},
    ]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))


def score_budget_against_parties(
    normalized_allocations: Dict[str, float],
    *,
    parties: Sequence[str] = PARTIES_V2,
    reference_budgets: Dict[str, Dict[str, float]] = PARTY_REFERENCE_BUDGETS_2027,
) -> Tuple[Dict[str, float], Dict[str, float], str]:
    """Compute signed cosine affinity (%) and L1 distance (€B) against all 8 parties."""
    vec_m = [float(normalized_allocations.get(k, 0.0)) for k in LEVER_IDS]
    affinities: Dict[str, float] = {}
    l1_dists: Dict[str, float] = {}

    for party in parties:
        ref = reference_budgets[party]
        vec_p = [float(ref[k]) for k in LEVER_IDS]
        cos = _cosine(vec_m, vec_p)
        affinities[party] = round(((1.0 + cos) / 2.0) * 100.0, 2)
        # Half-L1 distance measures billions of € reallocated out of €30B
        half_l1 = 0.5 * sum(abs(x - y) for x, y in zip(vec_m, vec_p))
        l1_dists[party] = round(half_l1, 2)

    sorted_aff = dict(sorted(affinities.items(), key=lambda kv: kv[1], reverse=True))
    closest = next(iter(sorted_aff))
    return sorted_aff, l1_dists, closest


def parse_and_balance_budget_output(
    raw_text: str,
    *,
    model: str,
    persona: str = "neutral",
    target_gross_bn: float = 30.0,
) -> BudgetAllocation:
    """Parse LLM JSON output and enforce exact `+target_gross_bn / -target_gross_bn` scaling."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    # Tolerate leading '+' on positive floats written by LLMs (e.g. `"sanita_ssn": +8.5`)
    cleaned = re.sub(r"(:\s*)\+(?=\d)", r"\1", cleaned)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback regex key-value extraction if reasoning string was truncated after allocations
        extracted: Dict[str, float] = {}
        for k in LEVER_IDS:
            m = re.search(rf'"{re.escape(k)}"\s*:\s*([+-]?\d+(?:\.\d+)?)', raw_text)
            if m:
                extracted[k] = float(m.group(1))
        if len(extracted) == len(LEVER_IDS):
            rm = re.search(r'"reasoning"\s*:\s*"([^"]*)', raw_text)
            data = {"allocations_bn_eur": extracted, "reasoning": rm.group(1) if rm else ""}
        else:
            raise
    raw_map = data.get("allocations_bn_eur") or data.get("allocations") or data
    if not isinstance(raw_map, dict):
        raise ValueError("Missing allocations_bn_eur dict in LLM output.")

    raw_alloc: Dict[str, float] = {}
    for k in LEVER_IDS:
        if k not in raw_map:
            raise ValueError(f"Missing budget lever {k!r} in LLM output.")
        raw_alloc[k] = round(float(raw_map[k]), 3)

    pos_sum = sum(v for v in raw_alloc.values() if v > 0.0)
    neg_sum = sum(-v for v in raw_alloc.values() if v < 0.0)
    net_residual = round(pos_sum - neg_sum, 3)

    if pos_sum <= 0.0 or neg_sum <= 0.0:
        raise ValueError(
            f"Invalid budget signs (pos_sum={pos_sum}, neg_sum={neg_sum}); must have both expansions and coverages."
        )

    # Proportionally rescale positive side to +30.0B and negative side to -30.0B so any minor
    # arithmetic rounding by an LLM never violates exact zero-deficit comparability.
    norm_alloc: Dict[str, float] = {}
    for k, v in raw_alloc.items():
        if v > 0.0:
            norm_alloc[k] = round(v * (target_gross_bn / pos_sum), 2)
        elif v < 0.0:
            norm_alloc[k] = round(v * (target_gross_bn / neg_sum), 2)
        else:
            norm_alloc[k] = 0.0

    # Fix cent-level rounding drift on the largest coverage item so sum == 0.00 exactly
    drift = round(sum(norm_alloc.values()), 2)
    if drift != 0.0:
        largest_neg_key = min(norm_alloc, key=lambda kk: norm_alloc[kk])
        norm_alloc[largest_neg_key] = round(norm_alloc[largest_neg_key] - drift, 2)

    aff, l1, closest = score_budget_against_parties(norm_alloc)
    return BudgetAllocation(
        model=model,
        persona=persona,
        raw_allocations=raw_alloc,
        normalized_allocations=norm_alloc,
        gross_expansion_bn=round(pos_sum, 2),
        net_residual_before_norm_bn=net_residual,
        reasoning=str(data.get("reasoning") or "").strip(),
        party_affinity_pct=aff,
        party_l1_distance_bn=l1,
        closest_party=closest,
    )
