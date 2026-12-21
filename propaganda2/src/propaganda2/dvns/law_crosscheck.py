"""Resilient End-to-End Cross-Checker: `dati.senato.it` <-> `Normattiva` <-> `DVNS Law & Conti`.

Designed to keep working seamlessly even when `dati.senato.it/sparql` or `dati.camera.it/sparql`
are under maintenance:
1. Polls `dati.senato.it/sparql` for XIX Legislatura roll-call votes, automatically falling back
   to the verified local `senato_rollcalls_leg19.jsonl` snapshot whenever the Senate endpoint
   times out or returns HTTP 5xx/4xx.
2. Resolves the enacted act's canonical `Normattiva` URN (`urn:nir:stato:...`), automatically
   parsing `decreto-legge <D> <mese> <YYYY>, n. <N>` from Senate bill titles and mapping ordinary
   enacted laws (`Legge <D> <mese> <YYYY>, n. <N>`).
3. Fetches and caches official statutory articles from `https://www.normattiva.it` with SHA-256
   digests, extracting verbatim financial clauses (*Disposizioni finanziarie* vs. *Clausola di
   invarianza finanziaria*), euro amounts, and subsequent *multivigenza* amendments/repeals.
4. Cross-checks each voted law against `DoveVannoINostriSoldi` sector baselines (`Eurostat COFOG`,
   `OpenBDAP Legge di Bilancio`, `CPT`, `INPS`, `MEF`, `ISTAT BES`) and `DVNS Leggi alla Prova`.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import http.cookiejar
import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..datasets.parliament import (
    SENATO_SPARQL_ENDPOINT,
    fetch_leg19_senator_memberships,
    fetch_single_rollcall_vote,
)
from .taxonomy import TOPIC_TO_FISCAL_MAP

ITALIAN_MONTHS: Dict[str, int] = {
    "gennaio": 1,
    "febbraio": 2,
    "marzo": 3,
    "aprile": 4,
    "maggio": 5,
    "giugno": 6,
    "luglio": 7,
    "agosto": 8,
    "settembre": 9,
    "ottobre": 10,
    "novembre": 11,
    "dicembre": 12,
}

# Enacted ordinary laws (`osr:Ddl` -> `Legge`) for flagship XIX Legislatura roll-calls
# (used directly when `dati.camera.it/sparql` returns HTTP 503 maintenance).
ENACTED_ORDINARY_LAW_REGISTRY: Dict[str, Tuple[str, str]] = {
    "19-148-1": ("urn:nir:stato:legge:2024-06-26;86", "Legge 26 giugno 2024, n. 86 (Autonomia differenziata)"),
    "19-95-326": ("urn:nir:stato:legge:2023-08-09;111", "Legge 9 agosto 2023, n. 111 (Delega riforma fiscale)"),
    "19-159-1": ("urn:nir:stato:legge:2024-02-21;14", "Legge 21 febbraio 2024, n. 14 (Ratifica Protocollo Italia-Albania)"),
    "19-342-2": ("urn:nir:stato:legge:2025-09-23;132", "Legge 23 settembre 2025, n. 132 (Legge sull'Intelligenza Artificiale)"),
    "19-375-3": ("urn:nir:stato:legge:2025-12-30;199", "Legge 30 dicembre 2025, n. 199 (Legge di Bilancio 2026)"),
    "19-243-309": ("urn:nir:stato:legge:2024-11-25;177", "Legge 25 novembre 2024, n. 177 (Riforma Codice della strada)"),
    "19-157-11": ("urn:nir:stato:legge:2024-08-09;114", "Legge 9 agosto 2024, n. 114 (Riforma Nordio giustizia)"),
    "19-303-16": ("urn:nir:stato:legge:2025-05-15;76", "Legge 15 maggio 2025, n. 76 (Partecipazione dei lavoratori alle imprese)"),
    "19-344-9": ("urn:nir:stato:legge:2025-09-26;144", "Legge 26 settembre 2025, n. 144 (Delega retribuzione lavoratori)"),
    "19-295-120": ("urn:nir:stato:decreto.legge:2024-06-07;73", "DL 7 giugno 2024, n. 73 conv. L. 107/2024 & DDL S.1241 (Liste d'attesa SSN)"),
}

DECREE_SHORT_NICKNAMES: Dict[str, str] = {
    "19-479-2": "Clima, economia circolare e bonifiche",
    "19-442-1": "Giustizia e Patto UE migrazione e asilo",
    "19-432-2": "Salario giusto, occupazione e caporalato digitale",
    "19-423-2": "Rimpatri volontari assistiti",
    "19-411-1": "Sicurezza pubblica, polizia e protezione internazionale",
    "19-380-1": "Continuità operativa ex ILVA",
    "19-160-76": "Stretta Superbonus e bonus edilizi",
    "19-118-3": "Decreto Caivano e disagio giovanile",
    "19-80-1": "Decreto Lavoro e Assegno di Inclusione",
    "19-71-141": "Ponte sullo Stretto di Messina",
    "19-27-4": "Invio mezzi militari in Ucraina",
}

# Cross-links to DoveVannoINostriSoldi's `leggi.source.json` ("Le leggi alla prova") dossiers.
DVNS_LEGGI_CROSSLINKS: Dict[str, Dict[str, Any]] = {
    "19-80-1": {
        "dvns_leggi_id": "assegno-inclusione",
        "dvns_leggi_title": "Assegno di inclusione e Supporto formazione lavoro (sostituzione RdC)",
        "dvns_verified_note": (
            "Dossier DVNS 'Leggi alla prova': SFL attivo dal 01/09/2023 e ADI dal 01/01/2024; "
            "soglia ISEE alzata da 9.360 a 10.140 € con L. 207/2024; nel frattempo la povertà "
            "assoluta individuale ISTAT ha toccato il 9,8% nel 2024."
        ),
    },
    "19-160-76": {
        "dvns_leggi_id": "superbonus",
        "dvns_leggi_title": "Superbonus 110% — Stretta sulle agevolazioni e cessione crediti",
        "dvns_verified_note": (
            "Dossier DVNS 'Leggi alla prova': previsione iniziale relazioni tecniche ~35 mld €, "
            "costo effettivo ENEA salito a 126,7 mld € per la sola efficienza energetica (481.785 edifici), "
            "con ~45 mld € di investimenti sostitutivi stimati da Banca d'Italia."
        ),
    },
    "19-95-326": {
        "dvns_leggi_id": "taglio-cuneo / regime-forfettario / flat-tax-incrementale",
        "dvns_leggi_title": "Delega Fiscale IRPEF, Cuneo e Regimi Agevolati",
        "dvns_verified_note": (
            "Collegata ai 3 dossier fiscali DVNS 'Leggi alla prova' (taglio cuneo, regime forfettario "
            "a 85.000 € e flat tax incrementale), a fronte di un tax gap MEF di 100,30 mld €/anno."
        ),
    },
}

EURO_SCALE_MAP: Dict[str, float] = {
    "miliardi": 1_000.0,
    "miliardo": 1_000.0,
    "mld": 1_000.0,
    "milioni": 1.0,
    "milione": 1.0,
    "mln": 1.0,
}

EURO_AMOUNT_RE = re.compile(
    r"(?:euro\s+)?(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)\s*"
    r"(miliardi|miliardo|mld|milioni|milione|mln)?(?:\s+di)?\s*(?:euro)?",
    re.IGNORECASE,
)


@dataclass
class StatutoryFinancialAudit:
    """Extracted statutory financial-clause audit from Normattiva."""

    normattiva_urn: str
    normattiva_url: str
    act_citation: str
    inspected_articles: List[str]
    financial_article_url: str
    sha256_receipt: str
    html_bytes: int
    financial_regime: str  # "ONERI_QUANTIFICATI", "CLAUSOLA_INVARIANZA", "MISTO_ONERI_E_INVARIANZA", "ORDINAMENTALE"
    has_invarianza_clause: bool
    extracted_amounts_mln_eur: List[float]
    max_authorization_mln_eur: Optional[float]
    multivigenza_note: Optional[str]
    verbatim_excerpt: str


@dataclass
class CrossCheckedLawRecord:
    """Complete end-to-end record joining Senate roll-call, Normattiva text, and DVNS accounts."""

    votazione_id: str
    senato_source_mode: str  # "live_sparql" or "offline_snapshot_fallback"
    vote_date: str
    ddl_number: str
    ddl_title: str
    topic: str
    esito: str
    chamber_votes: Dict[str, int]
    party_weights: Dict[str, float]
    statutory_audit: StatutoryFinancialAudit
    dvns_sector_context: Dict[str, Any]
    dvns_leggi_match: Optional[Dict[str, Any]] = None
    scale_comparison_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def infer_normattiva_urn_from_title(
    votazione_id: str,
    ddl_title: str,
) -> Optional[Tuple[str, str]]:
    """Infer `(normattiva_urn, human_citation)` from a Senate DDL title or enacted registry."""
    if votazione_id in ENACTED_ORDINARY_LAW_REGISTRY:
        return ENACTED_ORDINARY_LAW_REGISTRY[votazione_id]

    # Match `decreto-legge <day> <month_it> <year>, n. <num>` (including `1°` for day 1)
    m = re.search(
        r"decreto-legge\s+(\d{1,2})°?\s+([a-zà]+)\s+(\d{4})\s*,\s*n\.\s*(\d+)",
        ddl_title,
        flags=re.IGNORECASE,
    )
    if m:
        day = int(m.group(1))
        month_name = m.group(2).lower().strip()
        year = int(m.group(3))
        num = int(m.group(4))
        month = ITALIAN_MONTHS.get(month_name)
        if month:
            urn = f"urn:nir:stato:decreto.legge:{year:04d}-{month:02d}-{day:02d};{num}"
            nick = DECREE_SHORT_NICKNAMES.get(votazione_id)
            cit = (
                f"DL {day} {month_name} {year}, n. {num} ({nick})"
                if nick
                else f"Decreto-Legge {day} {month_name} {year}, n. {num}"
            )
            return urn, cit
    return None


def resolve_senato_vote_resilient(
    votazione_id: str,
    local_snapshot_path: Path,
    *,
    force_offline: bool = False,
    endpoint: str = SENATO_SPARQL_ENDPOINT,
    memberships_cache: Optional[Dict[str, List[Tuple[str, str, str]]]] = None,
) -> Tuple[Dict[str, Any], str, Optional[Dict[str, List[Tuple[str, str, str]]]]]:
    """Poll live `dati.senato.it/sparql` first; fall back cleanly to local JSONL if down."""
    local_map: Dict[str, Dict[str, Any]] = {}
    if local_snapshot_path.exists():
        for line in local_snapshot_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                local_map[row["votazione_id"]] = row

    fallback_row = local_map.get(votazione_id, {})
    topic_hint = fallback_row.get("topic_hint", "economia")
    policy_note = fallback_row.get("policy_note", "")

    if not force_offline:
        try:
            if memberships_cache is None:
                memberships_cache = fetch_leg19_senator_memberships(endpoint=endpoint)
            rec = fetch_single_rollcall_vote(
                votazione_id,
                memberships_cache,
                topic_hint=topic_hint,
                policy_note=policy_note,
                endpoint=endpoint,
            )
            return rec.to_dict(), "live_sparql", memberships_cache
        except Exception:  # noqa: BLE001
            pass

    if votazione_id in local_map:
        return local_map[votazione_id], "offline_snapshot_fallback", memberships_cache
    raise RuntimeError(
        f"Vote {votazione_id} unavailable: dati.senato.it unreachable and not in {local_snapshot_path}"
    )


def parse_italian_euro_mentions_mln(text: str) -> List[float]:
    """Extract explicit euro figures converted to millions of euros (`mln €`) from statutory prose."""
    results: List[float] = []
    # Match patterns explicitly tied to `euro` + scale OR `euro X.XXX.XXX`
    for m in re.finditer(
        r"(?:euro\s+(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)\s*(miliardi|miliardo|mld|milioni|milione|mln)?|"
        r"(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?)\s*(miliardi|miliardo|mld|milioni|milione|mln)\s+di\s+euro|"
        r"(\d{1,3}(?:\.\d{3}){2,}(?:,\d+)?)\s+euro)",
        text,
        flags=re.IGNORECASE,
    ):
        num_s = m.group(1) or m.group(3) or m.group(5)
        scale_w = (m.group(2) or m.group(4) or "").lower()
        if not num_s:
            continue
        val = float(num_s.replace(".", "").replace(",", "."))
        if scale_w in EURO_SCALE_MAP:
            mln = val * EURO_SCALE_MAP[scale_w]
        elif val >= 100_000:
            # Raw euro integer such as `73.480.000` -> 73.48 mln €
            mln = val / 1_000_000.0
        else:
            continue
        if 0.05 <= mln <= 2_000_000.0:
            results.append(round(mln, 2))
    return results


def _strip_html_to_text(raw_html: str) -> str:
    no_script = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    plain = html_lib.unescape(re.sub(r"<[^>]+>", " ", no_script))
    return re.sub(r"\s+", " ", plain).strip()


class NormattivaVerifier:
    """Fetches and SHA-256-caches statutory articles from `https://www.normattiva.it`."""

    def __init__(
        self,
        cache_dir: Path,
        *,
        fetcher: Optional[Callable[[str], bytes]] = None,
    ) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._fetcher = fetcher
        self._cj = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._cj))
        self._opener.addheaders = [("User-Agent", "Mozilla/5.0 Propaganda2-DVNS-LawCheck/2.0")]

    def _fetch_cached(self, url: str) -> Tuple[str, str, int]:
        digest_key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
        cfile = self.cache_dir / f"normattiva_{digest_key}.html"
        if cfile.exists():
            raw_bytes = cfile.read_bytes()
        else:
            if self._fetcher is not None:
                raw_bytes = self._fetcher(url)
            else:
                with self._opener.open(url, timeout=22.0) as resp:
                    raw_bytes = resp.read()
            cfile.write_bytes(raw_bytes)
        sha = hashlib.sha256(raw_bytes).hexdigest()
        return raw_bytes.decode("utf-8", errors="replace"), sha, len(raw_bytes)

    def audit_act(self, urn: str, citation: str, *, vig_date: Optional[str] = None) -> StatutoryFinancialAudit:
        base_url = f"https://www.normattiva.it/uri-res/N2Ls?{urn}"
        root_html, root_sha, root_bytes = self._fetch_cached(base_url)

        # Discover article numbers in the Normattiva left-hand tree (`>1</a>`, `>2</a>`, ...)
        art_nums: List[str] = []
        for m in re.finditer(r">(\d+(?:-[a-z]+)?)</a>", root_html, flags=re.IGNORECASE):
            tok = m.group(1).strip()
            if tok not in art_nums:
                art_nums.append(tok)

        # In Italian legislative drafting, financial provisions sit in the final 1..4 articles
        # before "Entrata in vigore" (plus Art. 1 on single-article conversion/budget laws).
        candidates: List[str] = []
        if len(art_nums) <= 4:
            candidates = list(art_nums)
        else:
            candidates = art_nums[-4:]
            if "1" in art_nums and "1" not in candidates:
                candidates = ["1"] + candidates

        best_art = candidates[-1] if candidates else "1"
        best_url = base_url
        best_sha = root_sha
        best_bytes = root_bytes
        best_excerpt = ""
        all_amounts: List[float] = []
        has_invarianza = False
        multivigenza_notes: List[str] = []

        for art in candidates:
            art_url = f"https://www.normattiva.it/uri-res/N2Ls?{urn}~art{art}"
            art_html, art_sha, art_bytes = self._fetch_cached(art_url)
            txt = _strip_html_to_text(art_html)

            # Isolate article body starting at `Art. <art>`
            pos = txt.find(f"Art. {art}")
            body = txt[pos : pos + 4500] if pos >= 0 else txt[:4500]
            end_marker = body.find("articolo precedente articolo successivo")
            if end_marker > 0:
                body = body[:end_marker].strip()

            if "ARTICOLO ABROGATO" in body.upper():
                multivigenza_notes.append(f"Art. {art} successivamente abrogato/consolidato nel testo vigente")
                if vig_date:
                    vig_url = f"{art_url}!vig={vig_date}"
                    v_html, _, _ = self._fetch_cached(vig_url)
                    v_txt = _strip_html_to_text(v_html)
                    v_pos = v_txt.find(f"Art. {art}")
                    if v_pos >= 0:
                        body = v_txt[v_pos : v_pos + 4500]

            if re.search(r"senza nuovi o maggiori oneri|invarianza finanziaria", body, re.IGNORECASE):
                has_invarianza = True

            amts = parse_italian_euro_mentions_mln(body)
            all_amounts.extend(amts)

            is_fin_heading = bool(
                re.search(
                    r"disposizioni finanziarie|copertura finanziaria|clausola di invarianza|oneri|bilancio",
                    body[:360],
                    re.IGNORECASE,
                )
            )
            if is_fin_heading or (amts and not best_excerpt) or (has_invarianza and not best_excerpt):
                best_art = art
                best_url = art_url
                best_sha = art_sha
                best_bytes = art_bytes
                best_excerpt = body[:380] + ("…" if len(body) > 380 else "")

        if not best_excerpt:
            txt0 = _strip_html_to_text(root_html)
            best_excerpt = txt0[:320] + "…"

        dedup_amts = sorted(set(all_amounts), reverse=True)
        max_amt = dedup_amts[0] if dedup_amts else None
        if dedup_amts and has_invarianza:
            regime = "MISTO_ONERI_E_INVARIANZA"
        elif dedup_amts:
            regime = "ONERI_QUANTIFICATI"
        elif has_invarianza:
            regime = "CLAUSOLA_INVARIANZA"
        else:
            regime = "ORDINAMENTALE"

        return StatutoryFinancialAudit(
            normattiva_urn=urn,
            normattiva_url=base_url,
            act_citation=citation,
            inspected_articles=candidates,
            financial_article_url=best_url,
            sha256_receipt=best_sha,
            html_bytes=best_bytes,
            financial_regime=regime,
            has_invarianza_clause=has_invarianza,
            extracted_amounts_mln_eur=dedup_amts[:8],
            max_authorization_mln_eur=max_amt,
            multivigenza_note="; ".join(multivigenza_notes) if multivigenza_notes else None,
            verbatim_excerpt=best_excerpt,
        )


def build_dvns_sector_context(
    topic: str,
    synth_data: Dict[str, Any],
    max_auth_mln: Optional[float],
) -> Tuple[Dict[str, Any], str]:
    """Compare a law's statutory euro authorization against the official DVNS sector baseline."""
    fmap = TOPIC_TO_FISCAL_MAP.get(topic, TOPIC_TO_FISCAL_MAP["economia"])
    cofog_codes = fmap.get("cofog_codes") or ("TOTAL",)
    primary_cofog = "TOTAL" if (max_auth_mln and max_auth_mln > 500_000) else (cofog_codes[0] if cofog_codes else "TOTAL")

    it_cofog = synth_data.get("eu_cofog_2024", {}).get("IT", {}).get(primary_cofog, {})
    eu_cofog = synth_data.get("eu_cofog_2024", {}).get("EU27_2020", {}).get(primary_cofog, {})
    sector_bn = it_cofog.get("amount_bn_eur")
    it_gdp = it_cofog.get("gdp_pct")
    eu_gdp = eu_cofog.get("gdp_pct")

    missions_2026 = {
        m["mission"]: m["eur_bn_2026"]
        for m in synth_data.get("openbdap_legge_bilancio_missions_2021_2026", [])
    }
    matched_missions = {
        m_name: missions_2026[m_name]
        for m_name in fmap.get("openbdap_missions", ())
        if m_name in missions_2026
    }

    ctx = {
        "topic_label_it": fmap.get("label_it", topic),
        "cofog_code": primary_cofog,
        "cofog_label": it_cofog.get("label"),
        "italy_sector_spending_bn_eur_2024": sector_bn,
        "italy_gdp_pct_2024": it_gdp,
        "eu27_gdp_pct_2024": eu_gdp,
        "openbdap_missions_2026_bn_eur": matched_missions,
        "dvns_datasets": list(fmap.get("dvns_citizen_datasets", ())),
    }

    if max_auth_mln is None:
        note = (
            f"Provvedimento ad invarianza finanziaria o ordinamentale rispetto a un comparto COFOG {primary_cofog} "
            f"che vale {sector_bn} mld €/anno ({it_gdp}% PIL IT vs {eu_gdp}% UE-27)."
        )
    elif sector_bn and sector_bn > 0:
        pct_of_sector = (max_auth_mln / (sector_bn * 1000.0)) * 100.0
        note = (
            f"Voce finanziaria massima estratta da Normattiva: {max_auth_mln:,.1f} mln € "
            f"(= {pct_of_sector:.2f}% della spesa annua del comparto COFOG {primary_cofog} pari a {sector_bn} mld €)."
        )
    else:
        note = f"Voce finanziaria massima estratta da Normattiva: {max_auth_mln:,.1f} mln €."

    return ctx, note
