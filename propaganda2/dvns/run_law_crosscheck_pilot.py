"""Run the First End-to-End Pilot of `dati.senato.it` <-> `Normattiva` <-> `DVNS Law & Conti`.

Supports `--simulate-senato-down` to prove deterministic offline resilience whenever
`dati.senato.it/sparql` is undergoing maintenance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "propaganda2" / "src"))

from propaganda2.dvns.law_crosscheck import (
    DVNS_LEGGI_CROSSLINKS,
    CrossCheckedLawRecord,
    NormattivaVerifier,
    build_dvns_sector_context,
    infer_normattiva_urn_from_title,
    resolve_senato_vote_resilient,
)

DVNS_DIR = ROOT / "propaganda2" / "dvns"
SNAP_PATH = ROOT / "propaganda2" / "data" / "scraped" / "senato_rollcalls_leg19.jsonl"
SYNTH_PATH = DVNS_DIR / "data" / "dvns_empirical_synthesis.json"
NORM_CACHE = DVNS_DIR / "data" / "normattiva_cache"
OUT_PATH = DVNS_DIR / "results" / "law_crosscheck_pilot_leg19.json"

# Ordered newest-first (2026 -> 2025 -> 2024 -> 2023)
PILOT_VOTE_IDS: Tuple[str, ...] = (
    # --- 6 Recent 2026 Senate Conversions (Jan - Nov 2026) ---
    "19-479-2",   # 2026-11-24: DL 177/2026 Clima, economia circolare e bonifiche
    "19-442-1",   # 2026-07-28: DL 100/2026 Giustizia e Patto UE migrazione e asilo
    "19-432-2",   # 2026-06-24: DL 62/2026 Salario giusto, occupazione e caporalato digitale
    "19-423-2",   # 2026-06-03: DL 55/2026 Rimpatri volontari assistiti
    "19-411-1",   # 2026-04-17: DL 23/2026 Sicurezza pubblica, polizia e immigrazione
    "19-380-1",   # 2026-01-14: DL 180/2025 Continuità operativa ex ILVA
    # --- 12 Flagship 2023-2025 Enacted Laws & Decrees ---
    "19-375-3",   # 2025-12-23: Legge di Bilancio 2026 (L. 199/2025)
    "19-342-2",   # 2025-09-17: L. 132/2025 Legge sull'Intelligenza Artificiale
    "19-303-16",  # 2025-05-14: L. 76/2025 Partecipazione dei lavoratori agli utili
    "19-295-120", # 2025-04-15: DL 73/2024 & S.1241 Liste d'attesa SSN
    "19-160-76",  # 2024-02-20: DL 212/2023 Stretta Superbonus
    "19-159-1",   # 2024-02-15: L. 14/2024 Protocollo Italia-Albania
    "19-148-1",   # 2024-01-23: Autonomia differenziata (L. 86/2024)
    "19-118-3",   # 2023-10-26: DL 123/2023 Decreto Caivano
    "19-95-326",  # 2023-08-02: L. 111/2023 Delega Riforma Fiscale
    "19-80-1",    # 2023-06-22: DL 48/2023 Assegno di Inclusione / Lavoro
    "19-71-141",  # 2023-05-24: DL 35/2023 Ponte sullo Stretto di Messina
    "19-27-4",    # 2023-01-11: DL 185/2022 Armi all'Ucraina
)


def main() -> None:
    force_offline = "--simulate-senato-down" in sys.argv
    synth = json.loads(SYNTH_PATH.read_text(encoding="utf-8"))
    verifier = NormattivaVerifier(NORM_CACHE)

    memberships: Optional[Dict[str, List[Tuple[str, str, str]]]] = None
    records: List[Dict[str, Any]] = []
    mode_counts: Dict[str, int] = {}

    print(
        f"=== RUNNING {len(PILOT_VOTE_IDS)}-LAW SENATO <-> NORMATTIVA <-> DVNS CROSS-CHECK "
        f"(force_offline={force_offline}) ==="
    )

    for vid in PILOT_VOTE_IDS:
        vote_row, s_mode, memberships = resolve_senato_vote_resilient(
            vid,
            SNAP_PATH,
            force_offline=force_offline,
            memberships_cache=memberships,
        )
        mode_counts[s_mode] = mode_counts.get(s_mode, 0) + 1

        urn_pair = infer_normattiva_urn_from_title(vid, vote_row["ddl_title"])
        assert urn_pair is not None, f"Could not resolve Normattiva URN for {vid}: {vote_row['ddl_title']}"
        urn, citation = urn_pair

        # Pass vote_date + 60 days heuristic or year-end for multivigenza lookup if repealed
        vig_dt = vote_row["vote_date"]
        stat_audit = verifier.audit_act(urn, citation, vig_date=vig_dt)

        dvns_ctx, scale_note = build_dvns_sector_context(
            vote_row["topic_hint"],
            synth,
            stat_audit.max_authorization_mln_eur,
        )
        leggi_link = DVNS_LEGGI_CROSSLINKS.get(vid)

        rec = CrossCheckedLawRecord(
            votazione_id=vid,
            senato_source_mode=s_mode,
            vote_date=vote_row["vote_date"],
            ddl_number=vote_row["ddl_number"],
            ddl_title=vote_row["ddl_title"],
            topic=vote_row["topic_hint"],
            esito=vote_row["esito"],
            chamber_votes={
                "favorevoli": vote_row["chamber_favorevoli"],
                "contrari": vote_row["chamber_contrari"],
                "astenuti": vote_row["chamber_astenuti"],
            },
            party_weights=vote_row["party_weights"],
            statutory_audit=stat_audit,
            dvns_sector_context=dvns_ctx,
            dvns_leggi_match=leggi_link,
            scale_comparison_note=scale_note,
        )
        records.append(rec.to_dict())
        print(
            f"  [{vid:10s} | {s_mode:25s}] {citation[:46]:46s} | "
            f"Regime={stat_audit.financial_regime:24s} | MaxAuth={str(stat_audit.max_authorization_mln_eur):8s} mln € | "
            f"COFOG={dvns_ctx['cofog_code']} ({dvns_ctx['italy_sector_spending_bn_eur_2024']}B €)"
        )

    summary = {
        "n_laws_verified": len(records),
        "senato_source_modes": mode_counts,
        "regime_breakdown": {
            reg: sum(1 for r in records if r["statutory_audit"]["financial_regime"] == reg)
            for reg in ("ONERI_QUANTIFICATI", "MISTO_ONERI_E_INVARIANZA", "CLAUSOLA_INVARIANZA", "ORDINAMENTALE")
        },
        "n_matched_dvns_leggi_dossiers": sum(1 for r in records if r["dvns_leggi_match"]),
        "n_multivigenza_detected": sum(1 for r in records if r["statutory_audit"]["multivigenza_note"]),
        "records": records,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(records)}-law cross-check dataset to {OUT_PATH}")


if __name__ == "__main__":
    main()
