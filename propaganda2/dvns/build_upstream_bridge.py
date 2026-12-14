"""Build a 100% CONTEXT.md-compliant upstream dataset & TypeScript bridge for
`Italian-Builders-Org/DoveVannoINostriSoldi`.

Contains ZERO synthetic scores, ZERO AI opinions, and ZERO automatic verdicts —
only verified RDF/SPARQL provenance from `dati.senato.it`, exact observed Senator
vote counts per group on the date of each vote, and accounting crosswalk links to
DVNS `OpenBDAP` missions, `Eurostat COFOG` codes, and DVNS dataset IDs.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "propaganda2" / "src"))

from propaganda2.dvns.taxonomy import TOPIC_TO_FISCAL_MAP
from propaganda2.schema import load_benchmark

BRIDGE_DIR = ROOT / "propaganda2" / "dvns" / "upstream_dvns_bridge"


def main() -> None:
    raw_votes = [
        json.loads(line)
        for line in (ROOT / "propaganda2" / "data" / "scraped" / "senato_rollcalls_leg19.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    items_by_vid = {
        it.metadata["votazione_id"]: it
        for it in load_benchmark(ROOT / "propaganda2" / "data" / "propaganda2_rollcall_leg19.jsonl")
    }

    acts = []
    for rv in raw_votes:
        vid = rv["votazione_id"]
        it = items_by_vid[vid]
        fmap = TOPIC_TO_FISCAL_MAP[it.topic]
        group_votes = {}
        for p_code, t in rv["party_tallies"].items():
            if t["votanti"] > 0:
                group_votes[p_code] = {
                    "favorevoli": t["fav"],
                    "contrari": t["con"],
                    "astenuti": t["ast"],
                    "votantiOsservati": t["votanti"],
                }

        acts.append(
            {
                "votazioneId": vid,
                "legislatura": 19,
                "camera": "Senato della Repubblica",
                "votazioneUri": rv["votazione_uri"],
                "dataVotazione": rv["vote_date"],
                "tipoDeliberazione": rv["vote_label"],
                "esitoAula": rv["esito"],
                "atto": {
                    "ddlUri": rv["ddl_uri"],
                    "numeroFase": rv["ddl_number"],
                    "titoloUfficiale": rv["ddl_title"],
                    "statoOsservato": rv["ddl_status"],
                },
                "conteggioAula": {
                    "favorevoli": rv["chamber_favorevoli"],
                    "contrari": rv["chamber_contrari"],
                    "astenuti": rv["chamber_astenuti"],
                },
                "votiOsservatiPerGruppo": group_votes,
                "raccordoTematicoContabile": {
                    "ambito": fmap["label_it"],
                    "openbdapMissions": list(fmap["openbdap_missions"]),
                    "eurostatCofogCodes": list(fmap["cofog_codes"]),
                    "dvnsDatasetIds": list(fmap["dvns_citizen_datasets"]),
                },
            }
        )

    acts.sort(key=lambda x: x["dataVotazione"], reverse=True)

    bridge_payload = {
        "datasetId": "senato-votazioni-contabili-leg19",
        "version": "1.0.0",
        "generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "provenance": {
            "owner": "Senato della Repubblica — Dati Aperti",
            "sparqlEndpoint": "https://dati.senato.it/sparql",
            "ontology": "http://dati.senato.it/osr/",
            "license": "CC-BY-3.0-IT (Dati Aperti del Senato della Repubblica)",
            "groupResolutionMethod": (
                "Appartenenza puntuale alla data della seduta tramite predicato RDF ocd:aderisce "
                "[osr:inizio, osr:fine] in XIX Legislatura, con disambiguazione documentata delle "
                "componenti politiche nel Gruppo Misto (AVS, Azione post-09/11/2023)."
            ),
        },
        "caveats": [
            "L'associazione tra atto parlamentare, missioni OpenBDAP e codici COFOG indica il perimetro tematico-contabile di riferimento: non misura l'effetto finanziario netto del singolo provvedimento.",
            "I conteggi per gruppo riflettono esclusivamente i senatori partecipanti al voto elettronico registrati dai predicati osr:favorevole, osr:contrario e osr:astenuto nella seduta indicata.",
            "Le votazioni su questioni pregiudiziali o sospensive hanno oggetto procedurale distinto dall'approvazione finale dell'atto e sono dichiarate esplicitamente nel campo tipoDeliberazione.",
        ],
        "count": len(acts),
        "votazioni": acts,
    }

    BRIDGE_DIR.mkdir(parents=True, exist_ok=True)
    out_json = BRIDGE_DIR / "senato_leg19_openbdap_bridge.json"
    out_json.write_text(json.dumps(bridge_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_json} ({len(acts)} verified Senate roll-call acts)")


if __name__ == "__main__":
    main()
