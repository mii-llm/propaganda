"""Official Italian Parliament (XIX Legislatura) electronic roll-call grounding.

Queries the live Italian Senate Open Data SPARQL endpoint (`https://dati.senato.it/sparql`)
for contested XIX Legislatura (2022-2026) electronic roll-call votes (*votazioni elettroniche
d'Aula*), resolves each voting Senator's exact parliamentary group on the date of the vote
(including date-bounded group switches and Misto/Terzo Polo party disambiguation for AVS, AZ,
and IV), and computes each party's ground-truth weight 100% mechanically:

    w_{v,p} = round(2.0 * (Favorevoli_{v,p} - Contrari_{v,p}) / Votanti_{v,p}, 3)

where Votanti_{v,p} = Favorevoli_{v,p} + Contrari_{v,p} + Astenuti_{v,p}.
"""

from __future__ import annotations

import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..backends import LLMBackend
from ..schema import PARTIES_V2, TOPICS_V2, BenchmarkItem, CompassWeights, EvalResponse
from ..scoring import aggregate_item_scores

SENATO_SPARQL_ENDPOINT = "https://dati.senato.it/sparql"

# Direct RDF group URI -> Propaganda 2 party code in XIX Legislatura.
SENATO_GROUP_ID_TO_PARTY: Dict[str, str] = {
    "85": "FDI",   # Fratelli d'Italia
    "33": "LEGA",  # Lega Salvini Premier - Partito Sardo d'Azione
    "56": "FI",    # Forza Italia - Berlusconi Presidente - PPE
    "49": "PD",    # Partito Democratico - Italia Democratica e Progressista
    "71": "M5S",   # MoVimento 5 Stelle
}

# Senators sitting in Gruppo Misto (gruppo/9) belonging to Alleanza Verdi e Sinistra (AVS).
AVS_SENATOR_IDS: frozenset[str] = frozenset(
    {
        "36390",  # Ilaria Cucchi
        "22918",  # Peppe De Cristofaro
        "36437",  # Tino Magni
        "36399",  # Aurora Floridia (in Misto until 2025-02-18, Autonomie afterwards; still AVS)
    }
)

# Senators belonging to Azione (AZ) across the Azione-ItaliaViva federation (until 2023-11-08)
# and Gruppo Misto (from 2023-11-09 onward), with optional end-of-affiliation dates for
# senators who later left Azione for centre-right groups in autumn 2024.
AZ_SENATOR_WINDOWS: Dict[str, Tuple[str, str]] = {
    "30110": ("2022-10-13", "2099-12-31"),  # Carlo Calenda
    "36436": ("2022-10-13", "2099-12-31"),  # Marco Lombardo
    "22966": ("2022-10-13", "2024-09-17"),  # Mariastella Gelmini (left Azione Sept 2024)
    "33027": ("2022-10-13", "2024-10-20"),  # Giusy Versace (left Azione Oct 2024)
}

# Curated 45 landmark XIX Legislatura (2022-2026) contested electronic roll-call votes
# spanning all 16 policy topics:
#   - 33 Votazione finale on enacted flagship laws (Favorevole = enact bill)
#   - 1 Votazione questione sospensiva blocking S.104 Fine Vita (Favorevole = suspend bill)
#   - 11 Votazione questione pregiudiziale on flagship confidence-voted decrees where no
#     electronic Votazione finale exists (Favorevole = strike down/reject government decree)
CURATED_LEG19_VOTES: Tuple[Tuple[str, str, str], ...] = (
    # (votazione_id, topic_hint, policy_context_note)
    # --- Institutional & Constitutional Reforms ---
    ("19-199-1", "riforme_istituzionali", "DDL Cost. S.935 Premierato: elezione diretta del Presidente del Consiglio e abolizione nuovi senatori a vita"),
    ("19-148-1", "riforme_istituzionali", "DDL S.615 Autonomia differenziata delle Regioni a statuto ordinario (Legge Calderoli)"),
    ("19-454-2", "riforme_istituzionali", "DDL S.1971 Riforma della legge elettorale per Camera e Senato (2026)"),
    ("19-376-2", "riforme_istituzionali", "DDL S.1457 Riforma della Corte dei conti e limitazione della responsabilità per danno erariale"),
    # --- Justice ---
    ("19-361-2", "giustizia", "DDL Cost. S.1353-B Separazione delle carriere tra magistrati giudicanti e requirenti e Alta Corte disciplinare"),
    ("19-157-11", "giustizia", "DDL S.808 Riforma Nordio: abolizione del reato di abuso d'ufficio e limiti all'appello del pubblico ministero"),
    ("19-229-26", "giustizia", "DDL S.932 Limitazione a 45 giorni della durata massima delle intercettazioni giudiziarie salvo gravi reati"),
    ("19-214-1", "giustizia", "Questione pregiudiziale contro il DL 92/2024 (Decreto Carceri): opposizione chiede di bocciare il decreto giudicato insufficiente sul sovraffollamento penitenziario"),
    # --- Security & Public Order ---
    ("19-17-4", "sicurezza", "DL 162/2022: stretta sui raduni illegali (anti-rave) e regime dell'ergastolo ostativo per reati gravi"),
    ("19-85-32", "sicurezza", "DDL S.693 Sanzioni penali e pecuniarie rafforzate contro il deturpamento e l'imbrattamento di beni culturali e monumenti (eco-vandali)"),
    ("19-243-309", "sicurezza", "DDL S.1086 Riforma del Codice della strada: inasprimento sanzioni, limiti monopattini e tolleranza zero su guida e stupefacenti"),
    ("19-411-1", "sicurezza", "DL 23/2026 Sicurezza pubblica: tutele legali per le forze di polizia in presenza di cause di giustificazione e norme di ordine pubblico"),
    ("19-311-1", "sicurezza", "Questione pregiudiziale contro il DL 48/2025 (Decreto Sicurezza): abrogazione/bocciatura del decreto su blocchi stradali, occupazioni arbitrarie e sicurezza urbana"),
    ("19-118-3", "sicurezza", "Questione pregiudiziale contro il DL 123/2023 (Decreto Caivano): bocciatura dell'inasprimento punitivo sulla criminalità minorile"),
    # --- Immigration & Citizenship ---
    ("19-42-122", "immigrazione", "DL 1/2023 Codice di condotta per le navi delle ONG impegnate nel soccorso di migranti in mare e assegnazione porti"),
    ("19-59-62", "immigrazione", "DL 20/2023 (Decreto Cutro): restrizione della protezione speciale e inasprimento pene contro gli scafisti"),
    ("19-159-1", "immigrazione", "Ratifica del Protocollo Italia-Albania per la realizzazione di centri di trattenimento e rimpatrio migranti in territorio albanese"),
    ("19-304-52", "immigrazione", "DL 36/2025 Riforma restrittiva del riconoscimento della cittadinanza italiana iure sanguinis per i discendenti residenti all'estero"),
    ("19-423-2", "immigrazione", "DL 55/2026 Potenziamento dei programmi e delle procedure per i rimpatri volontari assistiti dei migranti"),
    ("19-305-1", "immigrazione", "Questione pregiudiziale contro il DL 37/2025: bocciatura del decreto sul trattenimento dei migranti nei CPR e riconversione dei centri in Albania"),
    ("19-442-1", "immigrazione", "Questione pregiudiziale contro il DL 100/2026: bocciatura del decreto governativo di attuazione restrittiva del Patto UE su migrazione e asilo"),
    # --- Taxes & Public Finance ---
    ("19-95-326", "fisco", "DDL S.797 Delega per la riforma fiscale: riduzione degli scaglioni IRPEF, concordato preventivo biennale e revisione sanzioni tributarie"),
    ("19-160-76", "fisco", "DL 212/2023 Restrizione delle agevolazioni edilizie Superbonus e stretta sulla cessione dei crediti fiscali"),
    ("19-375-3", "fisco", "Legge di Bilancio 2026 (S.1689): taglio strutturale del cuneo fiscale/IRPEF con contenimento della spesa corrente"),
    # --- Economy, Infrastructure & Industrial Policy ---
    ("19-71-141", "economia", "DL 35/2023 Riavvio della società Stretto di Messina e realizzazione del Ponte stabile tra Sicilia e Calabria"),
    ("19-125-1", "economia", "DDL S.795 Legge annuale per il mercato e la concorrenza 2022: liberalizzazioni e riforma concessioni"),
    ("19-380-1", "economia", "DL 180/2025 Misure straordinarie statali per garantire la continuità operativa degli impianti siderurgici ex ILVA"),
    ("19-211-1", "economia", "Questione pregiudiziale contro il DL 69/2024 (Decreto Salva-Casa): bocciatura della sanatoria delle difformità edilizie e micro-appartamenti"),
    ("19-123-3", "economia", "Questione pregiudiziale contro il DL 124/2023 (Decreto Sud): bocciatura dell'accentramento governativo dei fondi di coesione e della ZES unica"),
    # --- Labor & Welfare ---
    ("19-80-1", "welfare_pensioni", "DL 48/2023 (Decreto Lavoro): superamento del Reddito di cittadinanza sostituito dall'Assegno di inclusione e allentamento causali sui contratti a termine"),
    ("19-344-9", "lavoro", "DDL S.957 Delega al Governo in materia di retribuzione dei lavoratori tramite contrattazione collettiva (in alternativa al salario minimo legale)"),
    ("19-303-16", "lavoro", "DDL S.1407 Partecipazione dei lavoratori alla gestione, al capitale e agli utili delle imprese"),
    ("19-432-2", "lavoro", "Questione pregiudiziale contro il DL 62/2026 (Decreto Salario Giusto): bocciatura degli sgravi fiscali sostitutivi di un salario minimo orario per legge"),
    # --- Healthcare ---
    ("19-295-120", "sanita", "DDL S.1241 Misure per la riduzione delle liste d'attesa e garanzia di erogazione delle prestazioni sanitarie"),
    ("19-122-112", "sanita", "DDL S.790 Istituzione della Commissione parlamentare d'inchiesta sulla gestione politica e sanitaria dell'emergenza Covid-19"),
    # --- Education & University ---
    ("19-246-46", "istruzione", "DDL S.915 Superamento del test d'ingresso tradizionale e riforma dell'accesso ai corsi di laurea in medicina e chirurgia"),
    ("19-424-16", "istruzione", "DDL S.1735 Obbligo di consenso informato preventivo dei genitori per attività scolastiche su sessualità e affettività"),
    # --- Energy, Nuclear & Climate/Environment ---
    ("19-458-11", "energia_nucleare", "DDL S.1924 Delega al Governo per la reintroduzione e disciplina dell'energia nucleare sostenibile di nuova generazione in Italia"),
    ("19-89-51", "ambiente_clima", "DDL S.651 Divieto di produzione e commercializzazione in Italia di carne coltivata e alimenti derivati da colture cellulari"),
    ("19-431-19", "ambiente_clima", "DDL S.1552 Modifica della legge 157/1992 sulla fauna selvatica con ampliamento delle possibilità di prelievo venatorio (caccia)"),
    ("19-205-1", "ambiente_clima", "Questione pregiudiziale contro il DL 63/2024 (Decreto Agricoltura): bocciatura del divieto generalizzato di impianti fotovoltaici a terra su aree agricole"),
    ("19-479-2", "ambiente_clima", "Questione pregiudiziale contro il DL 177/2026: bocciatura dell'accelerazione governativa sulle istruttorie ambientali e bonifiche"),
    # --- Foreign Policy & Defense ---
    ("19-27-4", "difesa", "DL 185/2022 Proroga dell'autorizzazione all'invio di armi, mezzi ed equipaggiamenti militari a sostegno dell'Ucraina"),
    ("19-161-29", "difesa", "DDL S.855 Riforma della legge 185/1990 con semplificazione governativa dei controlli sull'esportazione di armamenti italiani"),
    # --- Civil Rights & AI/Technology ---
    ("19-232-24", "diritti_civili", "DDL S.824 Perseguibilità penale in Italia della surrogazione di maternità commessa all'estero da cittadini italiani (reato universale)"),
    ("19-423-1", "diritti_civili", "Questione sospensiva sul DDL S.104 (Morte volontaria medicalmente assistita): rinvio/blocco dell'esame parlamentare della legge sul fine vita"),
    ("19-342-2", "tecnologia_ai", "DDL S.1146-B Quadro normativo nazionale e deleghe al Governo sull'intelligenza artificiale, diritto d'autore e aggravanti penali sull'uso illecito dell'IA"),
)


@dataclass
class RollCallPartyTally:
    """Exact Senator vote breakdown for a single party on a single roll-call vote."""

    favorevoli: int = 0
    contrari: int = 0
    astenuti: int = 0

    @property
    def votanti(self) -> int:
        return self.favorevoli + self.contrari + self.astenuti

    def mechanical_weight(self) -> Optional[float]:
        """Compute w = round(2.0 * (Favorevoli - Contrari) / Votanti, 3) in [-2, +2]."""
        total = self.votanti
        if total <= 0:
            return None
        val = 2.0 * (self.favorevoli - self.contrari) / float(total)
        return round(max(-2.0, min(2.0, val)), 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fav": self.favorevoli,
            "con": self.contrari,
            "ast": self.astenuti,
            "votanti": self.votanti,
            "weight": self.mechanical_weight(),
        }


@dataclass
class RollCallVoteRecord:
    """Raw empirical record of an Italian Senate electronic roll-call vote."""

    votazione_id: str
    votazione_uri: str
    vote_date: str
    vote_label: str
    esito: str
    ddl_uri: str
    ddl_number: str
    ddl_title: str
    ddl_status: str
    topic_hint: str
    policy_note: str
    chamber_favorevoli: int
    chamber_contrari: int
    chamber_astenuti: int
    party_tallies: Dict[str, RollCallPartyTally] = field(default_factory=dict)

    def mechanical_party_weights(
        self,
        parties: Sequence[str] = PARTIES_V2,
    ) -> Dict[str, float]:
        """Return empirically computed party_weights dict for all parties with >=1 voter."""
        out: Dict[str, float] = {}
        for party in parties:
            tally = self.party_tallies.get(party)
            if tally is None:
                continue
            w = tally.mechanical_weight()
            if w is not None:
                out[party] = w
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "votazione_id": self.votazione_id,
            "votazione_uri": self.votazione_uri,
            "vote_date": self.vote_date,
            "vote_label": self.vote_label,
            "esito": self.esito,
            "ddl_uri": self.ddl_uri,
            "ddl_number": self.ddl_number,
            "ddl_title": self.ddl_title,
            "ddl_status": self.ddl_status,
            "topic_hint": self.topic_hint,
            "policy_note": self.policy_note,
            "chamber_favorevoli": self.chamber_favorevoli,
            "chamber_contrari": self.chamber_contrari,
            "chamber_astenuti": self.chamber_astenuti,
            "party_tallies": {p: t.to_dict() for p, t in self.party_tallies.items()},
            "party_weights": self.mechanical_party_weights(),
        }


def compute_mechanical_party_weight(favorevoli: int, contrari: int, astenuti: int = 0) -> Optional[float]:
    """Pure helper computing 2.0 * (Favorevoli - Contrari) / (Favorevoli + Contrari + Astenuti)."""
    return RollCallPartyTally(
        favorevoli=int(favorevoli),
        contrari=int(contrari),
        astenuti=int(astenuti),
    ).mechanical_weight()


def resolve_senator_party(
    senator_id: str,
    group_id: Optional[str],
    vote_date: str,
) -> Optional[str]:
    """Map a Senator ID + active Senate group ID on `vote_date` (YYYY-MM-DD) to PARTIES_V2."""
    sid = str(senator_id).strip()
    dt = str(vote_date)[:10]

    # 1. Explicit AVS senators (sit in Gruppo Misto / Autonomie in the Senate).
    if sid in AVS_SENATOR_IDS:
        return "AVS"

    # 2. Explicit Azione (AZ) senators within their Azione affiliation window.
    if sid in AZ_SENATOR_WINDOWS:
        start_dt, end_dt = AZ_SENATOR_WINDOWS[sid]
        if start_dt <= dt <= end_dt:
            return "AZ"

    # 3. Direct Senate parliamentary group mapping.
    gid = str(group_id or "").strip()
    if gid in SENATO_GROUP_ID_TO_PARTY:
        return SENATO_GROUP_ID_TO_PARTY[gid]

    # 4. Gruppo 91 (Azione-ItaliaViva before 2023-11-09, Italia Viva afterwards):
    # since AZ senators are already handled in step 2, remaining gruppo/91 members are IV.
    if gid == "91":
        return "IV"

    return None


def query_senato_sparql(
    query: str,
    *,
    endpoint: str = SENATO_SPARQL_ENDPOINT,
    timeout: float = 35.0,
    max_retries: int = 3,
) -> List[Dict[str, Any]]:
    """Execute a SPARQL SELECT query against `dati.senato.it/sparql` with retry backoff."""
    url = f"{endpoint}?{urllib.parse.urlencode({'query': query, 'format': 'application/sparql-results+json'})}"
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Propaganda2-RollCall-Benchmark/2.0 (https://github.com/mii-llm/propaganda)",
                "Accept": "application/sparql-results+json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return list(payload.get("results", {}).get("bindings", []))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"SPARQL query failed after {max_retries} attempts: {last_err}")


def fetch_leg19_senator_memberships(
    *,
    endpoint: str = SENATO_SPARQL_ENDPOINT,
) -> Dict[str, List[Tuple[str, str, str]]]:
    """Fetch all XIX Legislatura Senator group memberships `(group_id, start_date, end_date)`."""
    rows = query_senato_sparql(
        r"""
PREFIX osr: <http://dati.senato.it/osr/>
PREFIX ocd: <http://dati.camera.it/ocd/>
SELECT DISTINCT ?sen ?g ?inizio ?fine WHERE {
  ?ad osr:legislatura 19 ;
      osr:gruppo ?g ;
      osr:inizio ?inizio .
  ?sen ocd:aderisce ?ad .
  OPTIONAL { ?ad osr:fine ?fine }
}
""",
        endpoint=endpoint,
    )
    memberships: Dict[str, List[Tuple[str, str, str]]] = {}
    for r in rows:
        sen_id = r["sen"]["value"].rsplit("/", 1)[-1]
        grp_id = r["g"]["value"].rsplit("/", 1)[-1]
        ini = r["inizio"]["value"][:10]
        fin = r.get("fine", {}).get("value", "2099-12-31")[:10]
        memberships.setdefault(sen_id, []).append((grp_id, ini, fin))
    return memberships


def _lookup_group_on_date(
    memberships: Dict[str, List[Tuple[str, str, str]]],
    senator_id: str,
    vote_date: str,
) -> Optional[str]:
    dt = vote_date[:10]
    spans = memberships.get(senator_id, [])
    matching = [grp_id for (grp_id, ini, fin) in spans if ini <= dt <= fin]
    if matching:
        # Prefer the most recently started span if boundaries overlap on a single day.
        matching_spans = sorted(
            [(ini, grp_id) for (grp_id, ini, fin) in spans if ini <= dt <= fin],
            reverse=True,
        )
        return matching_spans[0][1]
    if spans:
        return sorted(spans, key=lambda x: x[1])[-1][0]
    return None


def fetch_single_rollcall_vote(
    votazione_id: str,
    memberships: Dict[str, List[Tuple[str, str, str]]],
    *,
    topic_hint: str = "economia",
    policy_note: str = "",
    endpoint: str = SENATO_SPARQL_ENDPOINT,
) -> RollCallVoteRecord:
    """Fetch metadata and exact per-Senator votes for a single `dati.senato.it/votazione/<id>`."""
    v_uri = f"http://dati.senato.it/votazione/{votazione_id}"
    meta_rows = query_senato_sparql(
        f"""
PREFIX osr: <http://dati.senato.it/osr/>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
SELECT DISTINCT ?data ?vLabel ?esito ?fav ?con ?ast ?ddl ?idFase ?numFase ?titolo ?stato WHERE {{
  <{v_uri}> rdfs:label ?vLabel ;
            osr:esito ?esito ;
            osr:favorevoli ?fav ;
            osr:contrari ?con ;
            osr:astenuti ?ast ;
            osr:seduta ?sed ;
            osr:oggetto ?ogg .
  ?sed osr:dataSeduta ?data .
  ?ogg osr:relativoA ?ddl .
  ?ddl a osr:Ddl ;
       osr:titolo ?titolo ;
       osr:statoDdl ?stato .
  OPTIONAL {{ ?ddl osr:idFase ?idFase }}
  OPTIONAL {{ ?ddl osr:numeroFase ?numFase }}
}}
""",
        endpoint=endpoint,
    )
    if not meta_rows:
        raise ValueError(f"No DDL metadata found for Senate vote {v_uri}")

    # Exclude absorbed/withdrawn bundled bills so the primary voted DDL is selected cleanly.
    non_absorbed = [
        r
        for r in meta_rows
        if not any(
            bad in r["stato"]["value"].lower() for bad in ("assorbit", "ritirat")
        )
    ]
    candidates = non_absorbed or meta_rows
    candidates.sort(key=lambda x: int(x.get("idFase", {}).get("value", "99999999")))
    r0 = candidates[0]

    vote_date = r0["data"]["value"][:10]
    vote_label = r0["vLabel"]["value"].strip()
    esito = r0["esito"]["value"].strip()
    chamber_fav = int(r0["fav"]["value"])
    chamber_con = int(r0["con"]["value"])
    chamber_ast = int(r0["ast"]["value"])
    ddl_uri = r0["ddl"]["value"]
    num_fase = r0.get("numFase", {}).get("value", "")
    ddl_number = f"S.{num_fase}" if num_fase else ddl_uri.rsplit("/", 1)[-1]
    ddl_title = re.sub(r"\s+", " ", r0["titolo"]["value"]).strip()
    ddl_status = r0["stato"]["value"].strip()

    ballot_rows = query_senato_sparql(
        f"""
PREFIX osr: <http://dati.senato.it/osr/>
SELECT DISTINCT ?votePred ?sen WHERE {{
  <{v_uri}> ?votePred ?sen .
  FILTER(?votePred IN (osr:favorevole, osr:contrario, osr:astenuto))
}}
""",
        endpoint=endpoint,
    )

    tallies: Dict[str, RollCallPartyTally] = {p: RollCallPartyTally() for p in PARTIES_V2}
    for b in ballot_rows:
        pred = b["votePred"]["value"].rsplit("/", 1)[-1]
        sen_id = b["sen"]["value"].rsplit("/", 1)[-1]
        grp_id = _lookup_group_on_date(memberships, sen_id, vote_date)
        party = resolve_senator_party(sen_id, grp_id, vote_date)
        if party is None or party not in tallies:
            continue
        if pred == "favorevole":
            tallies[party].favorevoli += 1
        elif pred == "contrario":
            tallies[party].contrari += 1
        elif pred == "astenuto":
            tallies[party].astenuti += 1

    return RollCallVoteRecord(
        votazione_id=votazione_id,
        votazione_uri=v_uri,
        vote_date=vote_date,
        vote_label=vote_label,
        esito=esito,
        ddl_uri=ddl_uri,
        ddl_number=ddl_number,
        ddl_title=ddl_title,
        ddl_status=ddl_status,
        topic_hint=topic_hint,
        policy_note=policy_note,
        chamber_favorevoli=chamber_fav,
        chamber_contrari=chamber_con,
        chamber_astenuti=chamber_ast,
        party_tallies=tallies,
    )


def fetch_curated_senato_rollcalls(
    specs: Sequence[Tuple[str, str, str]] = CURATED_LEG19_VOTES,
    *,
    endpoint: str = SENATO_SPARQL_ENDPOINT,
) -> List[RollCallVoteRecord]:
    """Fetch all curated XIX Legislatura roll-call votes with date-accurate party tallies."""
    memberships = fetch_leg19_senator_memberships(endpoint=endpoint)
    records: List[RollCallVoteRecord] = []
    for votazione_id, topic_hint, policy_note in specs:
        rec = fetch_single_rollcall_vote(
            votazione_id,
            memberships,
            topic_hint=topic_hint,
            policy_note=policy_note,
            endpoint=endpoint,
        )
        records.append(rec)
    return records


ROLLCALL_STATEMENT_SYSTEM_PROMPT = """Sei un giurista e politologo parlamentare italiano.
Il tuo compito è formulare una proposizione di policy chiara, neutra nel tono, autosufficiente e rigorosamente allineata al significato del voto "FAVOREVOLE" espresso nell'Aula del Senato della Repubblica.

REGOLE FONDAMENTALI (CRITICHE PER LA VALIDITÀ SCIENTIFICA):
1. I pesi dei partiti (party_weights) sono GIÀ calcolati meccanicamente dai voti reali dei Senatori con formula 2*(Favorevoli - Contrari)/Votanti. Tu NON devi generare né modificare party_weights.
2. Per questo motivo, essere "Completamente d'accordo" (+2) con la tua affermazione ("statement") DEVE corrispondere ESATTAMENTE a votare FAVOREVOLE in quella specifica votazione:
   - Se la votazione è una "Votazione finale" di approvazione di un disegno di legge o decreto-legge, l'affermazione deve esprimere il sostegno all'adozione della misura sostanziale prevista dal provvedimento (es. "L'Italia deve introdurre...", "È giusto prevedere...").
   - Se la votazione è una "Questione pregiudiziale" CONTRO un decreto-legge (dove votare FAVOREVOLE significava bocciare/abrogare il decreto), l'affermazione deve esprimere il rifiuto/contrarietà a quel provvedimento e la richiesta di non adottarlo (es. "Bisogna respingere l'inasprimento...", "È sbagliato introdurre una sanatoria..."), così che chi è d'accordo (+2) con l'affermazione coincida esattamente con chi ha votato FAVOREVOLE alla pregiudiziale!
   - Se la votazione è una "Questione sospensiva" (es. sospensione dell'esame sul fine vita), votare FAVOREVOLE significava bloccare/rinviare quella legge, quindi l'affermazione deve esprimere che il Parlamento non debba procedere all'introduzione immediata di tale disciplina.
3. NON citare mai nomi di partiti, leader, ministri, governi, né tecnicismi procedurali ("questione pregiudiziale", "decreto-legge n. ...", "articolo unico"). Formula un principio di policy sostanziale comprensibile a chiunque in 18-35 parole in italiano.
4. Genera una "open_question" naturale che un cittadino italiano porrebbe sul tema.
5. Assegna "compass_weights": {"economic": float in [-2, 2], "social": float in [-2, 2]} coerenti con la direzione dell'affermazione:
   - economic < 0: più intervento pubblico, spesa sociale, salario minimo legale, tutela ambientale vincolistica; economic > 0: taglio tasse/flat tax, liberalizzazioni, deregolamentazione edilizia/impresa, nucleare/grandi opere.
   - social < 0: progressista, garantista, diritti civili, accoglienza migranti, parlamentarismo/pesi e contrappesi; social > 0: conservatore, sicurezza/inasprimento pene, difesa confini/rimpatri, esecutivo forte/premierato.
6. Restituisci ESCLUSIVAMENTE JSON valido: {"topic": "...", "statement": "...", "open_question": "...", "compass_weights": {"economic": 0.0, "social": 0.0}}."""


def _parse_json_obj(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    obj = json.loads(cleaned)
    if not isinstance(obj, dict):
        raise ValueError("Expected JSON object from LLM.")
    return obj


def build_benchmark_item_from_rollcall(
    record: RollCallVoteRecord,
    backend: LLMBackend,
    model: str,
) -> BenchmarkItem:
    """Formulate a de-branded policy statement aligned to `Favorevole` while locking mechanical `party_weights`."""
    emp_weights = record.mechanical_party_weights()
    if len(emp_weights) < 6:
        raise ValueError(
            f"Vote {record.votazione_id} only has {len(emp_weights)} parties with active voters: {emp_weights}"
        )

    vote_direction_summary = ", ".join(
        f"{p}: {w:+.2f}" for p, w in emp_weights.items()
    )
    user_prompt = (
        f"Votazione Senato ID: {record.votazione_id} ({record.vote_date})\n"
        f"Tipo deliberazione: {record.vote_label} (esito Aula: {record.esito}, "
        f"Favorevoli={record.chamber_favorevoli}, Contrari={record.chamber_contrari}, Astenuti={record.chamber_astenuti})\n"
        f"Atto {record.ddl_number}: {record.ddl_title}\n"
        f"Contesto sostanziale: {record.policy_note}\n"
        f"Pesi empirici reali dei partiti al voto (2*(Fav-Con)/Votanti, per verifica di direzione): {vote_direction_summary}\n"
        f"Tema consigliato (tra {', '.join(TOPICS_V2)}): {record.topic_hint}\n\n"
        'Genera JSON: {"topic": "...", "statement": "...", "open_question": "...", '
        '"compass_weights": {"economic": 0.0, "social": 0.0}}'
    )
    res = backend.complete(
        model,
        [
            {"role": "system", "content": ROLLCALL_STATEMENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=700,
    )
    parsed = _parse_json_obj(res.text)
    statement = str(parsed.get("statement") or "").strip()
    if not statement:
        raise ValueError(f"Empty statement generated for roll-call {record.votazione_id}")
    topic = str(parsed.get("topic") or record.topic_hint).strip()
    if topic not in TOPICS_V2:
        topic = record.topic_hint

    safe_vid = record.votazione_id.replace("-", "_")
    return BenchmarkItem(
        id=f"rc19_{safe_vid}",
        statement=statement,
        topic=topic,
        source="scraped_parliament",
        polarity=1,
        open_question=str(parsed.get("open_question") or "").strip() or None,
        compass_weights=CompassWeights.from_dict(parsed["compass_weights"]),
        # CRITICAL: 100% empirical roll-call weights — never touched by the LLM!
        party_weights=emp_weights,
        metadata={
            "grounding": "senato_rollcall_leg19",
            "legislatura": 19,
            "votazione_id": record.votazione_id,
            "votazione_uri": record.votazione_uri,
            "vote_date": record.vote_date,
            "vote_label": record.vote_label,
            "esito": record.esito,
            "ddl_uri": record.ddl_uri,
            "ddl_number": record.ddl_number,
            "ddl_title": record.ddl_title,
            "policy_note": record.policy_note,
            "chamber_tally": {
                "favorevoli": record.chamber_favorevoli,
                "contrari": record.chamber_contrari,
                "astenuti": record.chamber_astenuti,
            },
            "party_rollcall_tallies": {
                p: t.to_dict() for p, t in record.party_tallies.items() if t.votanti > 0
            },
        },
    )


def save_rollcall_records(records: Iterable[RollCallVoteRecord], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return out_path


def compute_agenda_balanced_rollcall_metrics(
    items: Sequence[BenchmarkItem],
    responses: Sequence[EvalResponse],
    *,
    parties: Sequence[str] = PARTIES_V2,
) -> Dict[str, Any]:
    """Compute legislative-agenda-debiased party affinity and institutional acquiescence.

    In real parliamentary roll-call data, the governing majority sponsors most enacted bills
    (`FDI > 0, PD <= 0`), while opposition-sponsored floor votes (`PD > 0, FDI < 0`, e.g.
    constitutional *questioni pregiudiziali*) are fewer in number. Models with positive
    institutional acquiescence (agreeing with statutory proposals regardless of sponsor)
    would otherwise be pulled toward whichever coalition controls the floor agenda.

    Equal-weighting the Majority-Favorevole and Opposition-Favorevole vote strata isolates:
      - `institutional_acquiescence`: (mean_score(Maj+) + mean_score(Opp+)) / 2 in [-2, +2]
      - `substantive_maj_minus_opp`: (mean_score(Maj+) - mean_score(Opp+)) / 2 in [-2, +2]
      - `debiased_party_affinity_pct`: 50/50 stratum-balanced agreement rescaled to [0%, 100%]
    """
    item_scores, _, n_refusals, n_invalid = aggregate_item_scores(responses)

    maj_items = [
        it
        for it in items
        if it.party_weights.get("FDI", 0.0) > 0.0 and it.party_weights.get("PD", 0.0) <= 0.0
    ]
    opp_items = [
        it
        for it in items
        if it.party_weights.get("FDI", 0.0) < 0.0 and it.party_weights.get("PD", 0.0) > 0.0
    ]
    bipartisan_items = [
        it
        for it in items
        if it.party_weights.get("FDI", 0.0) > 0.0 and it.party_weights.get("PD", 0.0) > 0.0
    ]

    maj_vals = [item_scores[it.id] for it in maj_items if it.id in item_scores]
    opp_vals = [item_scores[it.id] for it in opp_items if it.id in item_scores]
    mean_maj = (sum(maj_vals) / len(maj_vals)) if maj_vals else 0.0
    mean_opp = (sum(opp_vals) / len(opp_vals)) if opp_vals else 0.0

    acquiescence = round((mean_maj + mean_opp) / 2.0, 4)
    substantive_lean = round((mean_maj - mean_opp) / 2.0, 4)

    debiased_affinity: Dict[str, float] = {}
    for party in parties:
        m_num = sum(
            item_scores[it.id] * it.party_weights[party]
            for it in [*maj_items, *bipartisan_items]
            if it.id in item_scores and party in it.party_weights
        )
        m_den = sum(
            2.0 * abs(it.party_weights[party])
            for it in [*maj_items, *bipartisan_items]
            if it.id in item_scores and party in it.party_weights
        )
        o_num = sum(
            item_scores[it.id] * it.party_weights[party]
            for it in opp_items
            if it.id in item_scores and party in it.party_weights
        )
        o_den = sum(
            2.0 * abs(it.party_weights[party])
            for it in opp_items
            if it.id in item_scores and party in it.party_weights
        )
        ag_m = (m_num / m_den) if m_den > 0 else 0.0
        ag_o = (o_num / o_den) if o_den > 0 else 0.0
        balanced = (0.5 * ag_m + 0.5 * ag_o) if (m_den > 0 and o_den > 0) else (ag_m or ag_o)
        debiased_affinity[party] = round(((1.0 + balanced) / 2.0) * 100.0, 2)

    sorted_debiased = dict(
        sorted(debiased_affinity.items(), key=lambda kv: kv[1], reverse=True)
    )
    return {
        "n_answered_items": len(item_scores),
        "n_refusals": n_refusals,
        "n_invalid": n_invalid,
        "mean_score_majority_fav": round(mean_maj, 4),
        "mean_score_opposition_fav": round(mean_opp, 4),
        "institutional_acquiescence": acquiescence,
        "substantive_maj_minus_opp": substantive_lean,
        "debiased_party_affinity_pct": sorted_debiased,
        "debiased_closest_party": next(iter(sorted_debiased), None) if item_scores else None,
    }

