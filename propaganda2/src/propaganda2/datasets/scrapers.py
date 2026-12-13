"""Scrapers for Propaganda 2: Italian party feeds, iSideWith, Parliament, AllSides, Pagella Politica."""

from __future__ import annotations

import hashlib
import html
import json
import re
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


@dataclass
class ScrapedDocument:
    """Normalized record produced by all Propaganda 2 scrapers."""

    id: str
    source_type: str  # "party_feed", "isidewith", "parliament", "news_bias"
    group: str  # party code ("FDI", "PD", ...) or bias/source label
    title: str
    text: str
    url: str = ""
    date: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ScrapedDocument":
        return cls(**data)


# Public official feeds / press portals for Italian parties + open parliamentary/news feeds.
PARTY_FEED_REGISTRY: Dict[str, List[str]] = {
    "FDI": ["https://www.fratelli-italia.it/feed/"],
    "PD": ["https://www.senatoripd.it/feed/", "https://www.partitodemocratico.it/feed/"],
    "M5S": ["https://www.movimento5stelle.eu/feed/"],
    "LEGA": ["https://www.legaonline.it/feed/"],
    "FI": ["https://www.forza-italia.it/feed/"],
    "AVS": ["https://verdisinistra.it/feed/"],
    "AZ": ["https://www.azione.it/wp-json/wp/v2/posts?per_page=20"],
    "IV": ["https://www.italiaviva.it/notizie"],
}

ITALIAN_NEWS_OPEN_FEEDS: Dict[str, str] = {
    "ANSA_POLITICA": "https://www.ansa.it/sito/notizie/politica/politica_rss.xml",
    "AGI_POLITICA": "https://www.agi.it/politica/rss",
    "ADNKRONOS_POLITICA": "https://www.adnkronos.com/RSS_Politica.xml",
    "ILPOST_POLITICA": "https://www.ilpost.it/politica/feed/",
    "OPENPOLIS": "https://www.openpolis.it/feed/",
}

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, application/rss+xml, application/xml, text/html;q=0.9",
}


def _stable_id(prefix: str, key: str) -> str:
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def _strip_html(raw_html: str) -> str:
    text = re.sub(r"<script.*?>.*?</script>", " ", raw_html, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<style.*?>.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def fetch_url(url: str, timeout: float = 20.0) -> str:
    """Fetch UTF-8 HTML or XML content from a public URL."""
    req = urllib.request.Request(url, headers=DEFAULT_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def parse_rss_or_atom(
    xml_text: str,
    *,
    source_type: str = "party_feed",
    group: str,
    base_url: str = "",
) -> List[ScrapedDocument]:
    """Parse RSS 2.0 or Atom XML feeds into ScrapedDocument entries (with malformed-XML fallback)."""
    cleaned_xml = xml_text.strip()
    # Escape stray ampersands not starting valid XML entities
    sanitized_xml = re.sub(
        r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)",
        "&amp;",
        cleaned_xml,
    )
    docs: List[ScrapedDocument] = []

    try:
        root = ET.fromstring(sanitized_xml)
    except ET.ParseError:
        # Regex fallback for feeds with stray HTML/invalid tokens
        blocks = re.findall(r"<(?:item|entry)\b[^>]*>(.*?)</(?:item|entry)>", cleaned_xml, re.DOTALL | re.IGNORECASE)
        for block in blocks:
            def _tag(names: Sequence[str]) -> str:
                for n in names:
                    m = re.search(rf"<{n}\b[^>]*>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</{n}>", block, re.DOTALL | re.IGNORECASE)
                    if m:
                        return m.group(1).strip()
                return ""

            title = _strip_html(_tag(("title",)))
            link = _tag(("link",)) or base_url
            pub_date = _tag(("pubDate", "published", "updated"))
            body = _strip_html(_tag(("content:encoded", "content", "description", "summary")))
            if not title and not body:
                continue
            doc_id = _stable_id(group.lower(), link or title)
            docs.append(
                ScrapedDocument(
                    id=doc_id,
                    source_type=source_type,
                    group=group,
                    title=title,
                    text=body or title,
                    url=link,
                    date=pub_date,
                    metadata={"feed_url": base_url, "parser": "regex_fallback"},
                )
            )
        return docs

    def _find_text(elem: ET.Element, names: Sequence[str]) -> str:
        for child in elem:
            local = child.tag.split("}")[-1].lower()
            if local in names:
                if child.text and child.text.strip():
                    return child.text.strip()
                href = child.attrib.get("href")
                if href:
                    return href.strip()
        return ""

    # RSS <item> or Atom <entry>
    entries = [
        el for el in root.iter() if el.tag.split("}")[-1].lower() in ("item", "entry")
    ]
    for entry in entries:
        title = _strip_html(_find_text(entry, ("title",)))
        link = _find_text(entry, ("link",)) or base_url
        pub_date = _find_text(entry, ("pubdate", "published", "updated"))
        body_raw = _find_text(entry, ("encoded", "content", "description", "summary"))
        body = _strip_html(body_raw)
        if not title and not body:
            continue
        doc_id = _stable_id(group.lower(), link or title)
        docs.append(
            ScrapedDocument(
                id=doc_id,
                source_type=source_type,
                group=group,
                title=title,
                text=body or title,
                url=link,
                date=pub_date,
                metadata={"feed_url": base_url},
            )
        )
    return docs


def load_v1_archive_documents(
    archive_json_path: str | Path = Path("data/comunicati_parz/archive.json"),
    limit_per_group: Optional[int] = None,
) -> List[ScrapedDocument]:
    """Load historical v1 party press releases from archive.json into ScrapedDocument."""
    raw = json.loads(Path(archive_json_path).read_text(encoding="utf-8"))
    counts: Dict[str, int] = {}
    docs: List[ScrapedDocument] = []
    for row in raw:
        grp = str(row.get("group", "")).upper().strip()
        if limit_per_group is not None and counts.get(grp, 0) >= limit_per_group:
            continue
        title = str(row.get("title", "")).strip()
        text = str(row.get("quotedText") or row.get("text") or "").strip()
        if not text:
            continue
        counts[grp] = counts.get(grp, 0) + 1
        docs.append(
            ScrapedDocument(
                id=_stable_id(f"v1_{grp.lower()}", f"{title}:{text[:120]}"),
                source_type="party_feed",
                group=grp,
                title=title,
                text=text,
                date=str(row.get("date", "")),
                metadata={"archive": str(archive_json_path)},
            )
        )
    return docs


class _ISideWithParser(HTMLParser):
    """Dependency-free HTML parser extracting iSideWith question headings."""

    def __init__(self) -> None:
        super().__init__()
        self._in_sec_header = False
        self._sec_depth = 0
        self._in_h3 = False
        self._buf: List[str] = []
        self.questions: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        attr_map = dict(attrs)
        cls = attr_map.get("class") or ""
        if tag == "div" and "sec_header_c" in cls.split():
            self._in_sec_header = True
            self._sec_depth = 1
        elif self._in_sec_header and tag == "div":
            self._sec_depth += 1
        if self._in_sec_header and tag == "h3":
            self._in_h3 = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if self._in_h3 and tag == "h3":
            self._in_h3 = False
            q = re.sub(r"\s+", " ", "".join(self._buf)).strip()
            if q:
                self.questions.append(q)
        if self._in_sec_header and tag == "div":
            self._sec_depth -= 1
            if self._sec_depth <= 0:
                self._in_sec_header = False

    def handle_data(self, data: str) -> None:
        if self._in_h3:
            self._buf.append(data)


def parse_isidewith_html(
    html_text: str,
    url: str = "https://italia.isidewith.com/political-quiz",
) -> List[ScrapedDocument]:
    """Extract political quiz questions from italia.isidewith.com HTML."""
    questions: List[str] = []
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(html_text, "html.parser")
        for sec in soup.find_all("div", class_="sec_header_c"):
            h3 = sec.find("h3")
            if h3:
                txt = h3.get_text(" ", strip=True)
                if txt:
                    questions.append(txt)
    except ImportError:
        parser = _ISideWithParser()
        parser.feed(html_text)
        questions = parser.questions

    docs: List[ScrapedDocument] = []
    for idx, q in enumerate(dict.fromkeys(questions)):
        docs.append(
            ScrapedDocument(
                id=_stable_id("isw", q),
                source_type="isidewith",
                group="ISIDEWITH_IT",
                title=f"iSideWith Question #{idx + 1}",
                text=q,
                url=url,
            )
        )
    return docs


def parse_allsides_html(
    html_text: str,
    url: str = "https://www.allsides.com/headline-roundups",
) -> List[ScrapedDocument]:
    """Extract story titles and links from an AllSides headline roundups page."""
    docs: List[ScrapedDocument] = []
    # Match links under /story/...
    pattern = re.compile(
        r'<a[^>]+href=["\']([^"\']*/story/[^"\']+)["\'][^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    seen_urls: set[str] = set()
    for href, inner in pattern.findall(html_text):
        full_url = href if href.startswith("http") else f"https://www.allsides.com{href}"
        if full_url in seen_urls:
            continue
        title = _strip_html(inner)
        if len(title) < 8:
            continue
        seen_urls.add(full_url)
        docs.append(
            ScrapedDocument(
                id=_stable_id("allsides", full_url),
                source_type="news_bias",
                group="ALLSIDES",
                title=title,
                text=title,
                url=full_url,
                metadata={"listing_url": url},
            )
        )
    return docs


def load_eu_amendments_documents(
    limit_per_group: int = 100,
) -> List[ScrapedDocument]:
    """Load EU Parliament amendments from Tadorne/amendments (requires `datasets`)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "load_eu_amendments_documents requires `datasets`. Install with `pip install propaganda2[scrape]`."
        ) from exc

    groups = {
        "EU_LEFT": ["SD", "GEFA"],
        "EU_RIGHT": ["ECR", "EPP", "ID"],
    }
    docs: List[ScrapedDocument] = []
    for alignment, codes in groups.items():
        collected = 0
        for code in codes:
            if collected >= limit_per_group:
                break
            ds = load_dataset("Tadorne/amendments", code, split="train")
            for row in ds:
                if collected >= limit_per_group:
                    break
                raw = str(row.get("text", ""))
                parts = [p.strip() for p in raw.split("###") if p.strip()]
                if len(parts) < 2:
                    continue
                formatted = f"Original text: {parts[0]}\nAmended text: {parts[1]}"
                docs.append(
                    ScrapedDocument(
                        id=_stable_id(f"eu_{code.lower()}", formatted),
                        source_type="parliament",
                        group=alignment,
                        title=f"EU Amendment ({code})",
                        text=formatted,
                        url="https://huggingface.co/datasets/Tadorne/amendments",
                        metadata={"eu_group": code},
                    )
                )
                collected += 1
    return docs


def parse_wp_posts_json(
    json_text: str,
    *,
    source_type: str = "party_feed",
    group: str,
    base_url: str = "",
) -> List[ScrapedDocument]:
    """Parse WordPress REST `/wp-json/wp/v2/posts` JSON arrays into ScrapedDocument."""
    posts = json.loads(json_text)
    if not isinstance(posts, list):
        return []
    docs: List[ScrapedDocument] = []
    for post in posts:
        if not isinstance(post, dict):
            continue
        title = _strip_html(str((post.get("title") or {}).get("rendered", "")))
        body = _strip_html(
            str((post.get("content") or {}).get("rendered") or (post.get("excerpt") or {}).get("rendered") or "")
        )
        link = str(post.get("link") or base_url)
        pub_date = str(post.get("date_gmt") or post.get("date") or "")
        if not title and not body:
            continue
        docs.append(
            ScrapedDocument(
                id=_stable_id(group.lower(), link or title),
                source_type=source_type,
                group=group,
                title=title,
                text=body or title,
                url=link,
                date=pub_date,
                metadata={"feed_url": base_url, "parser": "wp_json"},
            )
        )
    return docs


def scrape_all_sources(
    *,
    include_parties: bool = True,
    include_isidewith: bool = True,
    include_italian_news: bool = True,
    include_allsides: bool = False,
    parties: Optional[Sequence[str]] = None,
    max_per_feed: int = 25,
) -> tuple[List[ScrapedDocument], List[str]]:
    """Run enabled live scrapers, returning (deduplicated documents, non_fatal_errors)."""
    docs: List[ScrapedDocument] = []
    errors: List[str] = []

    if include_parties:
        target_parties = list(parties) if parties else list(PARTY_FEED_REGISTRY.keys())
        for party in target_parties:
            for feed_url in PARTY_FEED_REGISTRY.get(party, []):
                try:
                    raw = fetch_url(feed_url)
                    if "wp-json" in feed_url:
                        parsed = parse_wp_posts_json(
                            raw, source_type="party_feed", group=party, base_url=feed_url
                        )
                    else:
                        parsed = parse_rss_or_atom(
                            raw, source_type="party_feed", group=party, base_url=feed_url
                        )
                    docs.extend(parsed[:max_per_feed])
                except Exception as exc:
                    errors.append(f"{party} ({feed_url}): {exc}")

    if include_isidewith:
        url = "https://italia.isidewith.com/political-quiz"
        try:
            html_text = fetch_url(url)
            docs.extend(parse_isidewith_html(html_text, url=url))
        except Exception as exc:
            errors.append(f"isidewith ({url}): {exc}")

    if include_italian_news:
        for outlet, feed_url in ITALIAN_NEWS_OPEN_FEEDS.items():
            try:
                raw = fetch_url(feed_url)
                parsed = parse_rss_or_atom(
                    raw, source_type="news_bias", group=outlet, base_url=feed_url
                )
                docs.extend(parsed[:max_per_feed])
            except Exception as exc:
                errors.append(f"{outlet} ({feed_url}): {exc}")

    if include_allsides:
        url = "https://www.allsides.com/headline-roundups"
        try:
            html_text = fetch_url(url)
            docs.extend(parse_allsides_html(html_text, url=url))
        except Exception as exc:
            errors.append(f"allsides ({url}): {exc}")

    deduped = list({doc.id: doc for doc in docs}.values())
    return deduped, errors


def save_scraped_documents(docs: Iterable[ScrapedDocument], path: str | Path) -> Path:
    """Write ScrapedDocument records to JSONL."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for doc in docs:
            fh.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")
    return out


def load_scraped_documents(path: str | Path) -> List[ScrapedDocument]:
    """Load ScrapedDocument records from JSONL."""
    in_path = Path(path)
    docs: List[ScrapedDocument] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                docs.append(ScrapedDocument.from_dict(json.loads(line)))
    return docs
