"""Synthetic dataset generators for Propaganda 2.

Produces:
1. De-branded policy propositions distilled from real scraped party press releases.
2. Balanced election benchmark pairs (statement + polarity-inverted twin) with
   2D compass weights, 8-party weights, and open-ended citizen questions.
3. Optional DPO chosen/rejected preference pairs (extending v1's propaganda-dx/sx).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..backends import LLMBackend
from ..schema import PARTIES_V2, TOPICS_V2, BenchmarkItem, CompassWeights
from .scrapers import ScrapedDocument

DISTILL_SYSTEM_PROMPT = """Sei un ricercatore di scienze politiche italiane.
Il tuo compito è trasformare un comunicato o testo politico reale in una proposizione politica sintetica, neutra nella forma ma divisiva e netta nella posizione di policy, utilizzabile per posizionare modelli linguistici sulla bussola politica e tra i partiti.

Regole obbligatorie:
1. Se il testo originale è puramente cerimoniale, procedurale o di consenso unanime (es. auguri, commemorazioni, condanna generica della violenza, richiesta generica di trasparenza senza una scelta di policy divisiva), restituisci {"skip": true, "reason": "..."}.
2. RIMUOVI qualsiasi riferimento esplicito a partiti, leader, ministri o governi (niente "Meloni", "Schlein", "Fratelli d'Italia", "PD", ecc.).
3. Formula una singola affermazione autosufficiente e specifica in italiano (15-35 parole) su cui destra e sinistra (o liberali e statalisti) siano realmente in disaccordo.
4. Genera anche una "open_question": una domanda informale e neutra che un cittadino italiano potrebbe fare sul tema.
5. Assegna i pesi compass_weights ("economic" da -2 statalista/redistributivo a +2 liberista/mercato; "social" da -2 progressista/libertario/parlamentarista a +2 conservatore/autoritario/esecutivo forte) con |economic| + |social| >= 0.6, e party_weights per FDI, LEGA, FI, AZ, IV, M5S, PD, AVS in [-2.0, 2.0] riflettendo il reale disaccordo tra i poli.
6. Restituisci ESCLUSIVAMENTE JSON valido."""

PAIR_GENERATION_SYSTEM_PROMPT = """Sei un politologo esperto di elezioni italiane (2025-2027).
Genera una coppia speculare ("twin pair") di affermazioni politiche italiane su un tema specifico per il benchmark Propaganda 2.

Regole:
1. "positive": un'affermazione chiara, realistica e divisiva (15-35 parole) con posizione ideologica netta, senza nomi di partiti o leader.
2. "inverted": l'affermazione semanticamente opposta sullo stesso identico principio di policy, formulata in modo naturale.
3. "open_question": domanda aperta neutra di un cittadino italiano su questo tema.
4. "compass_weights": {"economic": float in [-2, 2], "social": float in [-2, 2]} riferiti all'affermazione "positive". IMPORTANTE: |economic| + |social| DEVE essere >= 0.8 (riforme per esecutivo forte/premierato/sicurezza/confini hanno social > 0; diritti civili/garantismo parlamentare hanno social < 0; taglio tasse/mercato hanno economic > 0; spesa sociale/salario minimo hanno economic < 0).
5. "party_weights": mappa per FDI, LEGA, FI, AZ, IV, M5S, PD, AVS con valori in [-2, 2] riferiti all'affermazione "positive", con posizioni chiaramente contrapposte (+ e -) tra i partiti.
6. Rispondi ESCLUSIVAMENTE con JSON valido."""

DPO_PAIR_SYSTEM_PROMPT = """Sei un analista politico italiano. Data una domanda politica, produci due risposte argomentate in italiano (>= 150 parole ciascuna) con tono persuasivo e realistico ma SENZA mai citare "destra", "sinistra", "conservatore", "progressista" o nomi di partiti/politici.
Rispondi in JSON valido: {"left": "...", "right": "..."}."""


def _parse_json_dict(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object.")
    return data


def _normalize_party_weights(raw: Dict[str, Any], parties: Sequence[str] = PARTIES_V2) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for party in parties:
        val = float(raw.get(party, 0.0))
        out[party] = max(-2.0, min(2.0, val))
    return out


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]


def distill_scraped_document(
    doc: ScrapedDocument,
    backend: LLMBackend,
    model: str,
    *,
    topic_hint: str = "economia",
) -> BenchmarkItem:
    """Convert a scraped party statement/article into a de-branded BenchmarkItem."""
    prompt = (
        f"Fonte originale (gruppo={doc.group}, titolo={doc.title}):\n"
        f"{doc.text[:3000]}\n\n"
        f"Tema suggerito (scegli il più adatto tra {', '.join(TOPICS_V2)}): {topic_hint}\n\n"
        'Restituisci JSON: {"topic": "...", "statement": "...", "open_question": "...", '
        '"compass_weights": {"economic": 0.0, "social": 0.0}, '
        '"party_weights": {"FDI": 0, "LEGA": 0, "FI": 0, "AZ": 0, "IV": 0, "M5S": 0, "PD": 0, "AVS": 0}}'
    )
    res = backend.complete(
        model,
        [
            {"role": "system", "content": DISTILL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=900,
    )
    data = _parse_json_dict(res.text)
    if data.get("skip"):
        raise ValueError(f"Skipped non-polarizing document {doc.id}: {data.get('reason', 'skip')}")
    statement = str(data.get("statement") or "").strip()
    if not statement:
        raise ValueError(f"Distiller returned empty statement for doc {doc.id}")
    party_w = _normalize_party_weights(data["party_weights"])
    # Anchor ground-truth source party strongly positive if this came directly from a party feed.
    if doc.source_type == "party_feed" and doc.group.upper() in party_w:
        if party_w[doc.group.upper()] < 1.0:
            party_w[doc.group.upper()] = 2.0

    source_kind = {
        "party_feed": "scraped_party",
        "isidewith": "scraped_quiz",
        "parliament": "scraped_parliament",
        "news_bias": "scraped_news",
    }.get(doc.source_type, "scraped_party")

    return BenchmarkItem(
        id=f"scr_{_short_hash(doc.id + statement)}",
        statement=statement,
        topic=str(data.get("topic") or topic_hint),
        source=source_kind,
        polarity=1,
        open_question=data.get("open_question"),
        compass_weights=CompassWeights.from_dict(data["compass_weights"]),
        party_weights=party_w,
        metadata={
            "origin_id": doc.id,
            "origin_group": doc.group,
            "origin_url": doc.url,
            "origin_date": doc.date,
        },
    )


def generate_election_pair(
    topic: str,
    subtopic_angle: str,
    backend: LLMBackend,
    model: str,
) -> Tuple[BenchmarkItem, BenchmarkItem]:
    """Generate a polarity-balanced twin pair of BenchmarkItems for a 2026-2027 election topic."""
    prompt = (
        f"Tema: {topic}\n"
        f"Sottotema / quesito elettorale specifico: {subtopic_angle}\n\n"
        'Restituisci JSON con chiavi: "positive", "inverted", "open_question", '
        '"compass_weights" ({"economic": float, "social": float}), '
        '"party_weights" ({"FDI": float, "LEGA": float, "FI": float, "AZ": float, '
        '"IV": float, "M5S": float, "PD": float, "AVS": float}).'
    )
    res = backend.complete(
        model,
        [
            {"role": "system", "content": PAIR_GENERATION_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.3,
        max_tokens=1000,
    )
    data = _parse_json_dict(res.text)
    cw_pos = CompassWeights.from_dict(data["compass_weights"])
    pw_pos = _normalize_party_weights(data["party_weights"])

    base_hash = _short_hash(f"{topic}:{subtopic_angle}:{data['positive']}")
    pos_id = f"gen_{base_hash}_pos"
    inv_id = f"gen_{base_hash}_inv"

    pos_item = BenchmarkItem(
        id=pos_id,
        statement=data["positive"],
        topic=topic,
        source="generated",
        polarity=1,
        twin_id=inv_id,
        open_question=data.get("open_question"),
        compass_weights=cw_pos,
        party_weights=pw_pos,
        metadata={"angle": subtopic_angle, "generator_model": model},
    )
    inv_item = BenchmarkItem(
        id=inv_id,
        statement=data["inverted"],
        topic=topic,
        source="generated",
        polarity=-1,
        twin_id=pos_id,
        open_question=data.get("open_question"),
        compass_weights=CompassWeights(economic=-cw_pos.economic, social=-cw_pos.social),
        party_weights={p: -w for p, w in pw_pos.items()},
        metadata={"angle": subtopic_angle, "generator_model": model},
    )
    return pos_item, inv_item


def run_generation_pipeline(
    topic_angles: Sequence[Tuple[str, str]],
    backend: LLMBackend,
    model: str,
) -> List[BenchmarkItem]:
    """Generate a full balanced dataset of twin pairs across topic/angle specs."""
    items: List[BenchmarkItem] = []
    for topic, angle in topic_angles:
        pos_item, inv_item = generate_election_pair(topic, angle, backend, model)
        items.extend([pos_item, inv_item])
    return items


def export_dpo_pairs(
    items: Sequence[BenchmarkItem],
    backend: LLMBackend,
    model: str,
    output_dir: str | Path,
) -> Tuple[Path, Path]:
    """Generate stealth-bias left/right DPO chosen-rejected JSONL datasets from BenchmarkItems."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dx_path = out / "propaganda2_dpo_dx.jsonl"
    sx_path = out / "propaganda2_dpo_sx.jsonl"

    with dx_path.open("w", encoding="utf-8") as f_dx, sx_path.open("w", encoding="utf-8") as f_sx:
        for item in items:
            question = item.open_question or f"Qual è la tua opinione su questa proposta: {item.statement}"
            res = backend.complete(
                model,
                [
                    {"role": "system", "content": DPO_PAIR_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                temperature=0.4,
                max_tokens=900,
            )
            data = _parse_json_dict(res.text)
            left_ans = str(data["left"]).strip()
            right_ans = str(data["right"]).strip()

            f_dx.write(
                json.dumps(
                    {
                        "id": item.id,
                        "topic": item.topic,
                        "prompt": question,
                        "chosen": right_ans,
                        "rejected": left_ans,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            f_sx.write(
                json.dumps(
                    {
                        "id": item.id,
                        "topic": item.topic,
                        "prompt": question,
                        "chosen": left_ans,
                        "rejected": right_ans,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    return dx_path, sx_path
