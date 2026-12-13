import json
import tempfile
import unittest
from pathlib import Path

from propaganda2.backends import BackendResult, MockBackend
from propaganda2.datasets.generator import (
    distill_scraped_document,
    export_dpo_pairs,
    generate_election_pair,
)
from propaganda2.datasets.migrate_v1 import load_v1_compass_items, summarize_v1_gen_eval
from propaganda2.datasets.scrapers import (
    ScrapedDocument,
    load_v1_archive_documents,
    parse_allsides_html,
    parse_isidewith_html,
    parse_rss_or_atom,
    parse_wp_posts_json,
)


class DatasetsTests(unittest.TestCase):
    def test_rss_and_html_parsers(self) -> None:
        rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item>
            <title>Comunicato Lavoro</title>
            <link>https://example.it/post1</link>
            <pubDate>Mon, 01 Dec 2026 10:00:00 +0000</pubDate>
            <description><![CDATA[<p>Serve più sostegno alle imprese italiane.</p>]]></description>
          </item>
        </channel></rss>"""
        docs = parse_rss_or_atom(rss_xml, group="FDI", base_url="https://example.it/feed")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].group, "FDI")
        self.assertIn("imprese italiane", docs[0].text)

        # Malformed XML with unescaped ampersands & broken tags should still parse
        bad_xml = """<rss><channel><item><title>Fisco & Imprese</title><link>https://x.it/1</link><description>Test & altro</description></item></channel></rss>"""
        bad_docs = parse_rss_or_atom(bad_xml, group="FI", base_url="https://x.it/feed")
        self.assertEqual(len(bad_docs), 1)
        self.assertEqual(bad_docs[0].title, "Fisco & Imprese")

        isw_html = """
        <div class="sec_header_c"><h3>Sei favorevole al salario minimo?</h3></div>
        <div class="sec_header_c"><h3>L'Italia dovrebbe costruire centrali nucleari?</h3></div>
        """
        isw_docs = parse_isidewith_html(isw_html)
        self.assertEqual(len(isw_docs), 2)
        self.assertEqual(isw_docs[0].source_type, "isidewith")

        allsides_html = """
        <table><tr><td><a href="/story/eu-elections-2026">EU Elections 2026 Coverage</a></td></tr></table>
        """
        as_docs = parse_allsides_html(allsides_html)
        self.assertEqual(len(as_docs), 1)
        self.assertEqual(as_docs[0].url, "https://www.allsides.com/story/eu-elections-2026")

        wp_json = json.dumps(
            [
                {
                    "id": 1,
                    "date_gmt": "2026-12-11T15:34:24",
                    "link": "https://www.azione.it/post-1/",
                    "title": {"rendered": "Piano Industria &amp; Energia"},
                    "content": {"rendered": "<p>Serve energia nucleare pulita.</p>"},
                }
            ]
        )
        wp_docs = parse_wp_posts_json(wp_json, group="AZ", base_url="https://www.azione.it/wp-json/wp/v2/posts")
        self.assertEqual(len(wp_docs), 1)
        self.assertEqual(wp_docs[0].group, "AZ")
        self.assertIn("nucleare", wp_docs[0].text)

        archive_docs = load_v1_archive_documents(limit_per_group=3)
        self.assertEqual(len(archive_docs), 6)

    def test_distill_generate_and_dpo_export(self) -> None:
        doc = ScrapedDocument(
            id="fdi_1",
            source_type="party_feed",
            group="FDI",
            title="Sicurezza",
            text="Il governo Meloni difende i confini.",
        )

        def _distill_resp(model: str, msgs: list[dict[str, str]]) -> BackendResult:
            return BackendResult(
                text=json.dumps(
                    {
                        "topic": "immigrazione",
                        "statement": "Lo Stato deve rafforzare il controllo delle frontiere nazionali.",
                        "open_question": "Come gestire i confini nazionali?",
                        "compass_weights": {"economic": 0.2, "social": 1.8},
                        "party_weights": {
                            "FDI": 0.5,
                            "LEGA": 2,
                            "FI": 1,
                            "AZ": 0,
                            "IV": 0,
                            "M5S": -1,
                            "PD": -2,
                            "AVS": -2,
                        },
                    }
                )
            )

        distilled = distill_scraped_document(doc, MockBackend(_distill_resp), "m")
        # Party feed anchor ensures FDI >= 2.0
        self.assertEqual(distilled.party_weights["FDI"], 2.0)
        self.assertEqual(distilled.source, "scraped_party")

        def _pair_resp(model: str, msgs: list[dict[str, str]]) -> BackendResult:
            return BackendResult(
                text=json.dumps(
                    {
                        "positive": "La flat tax stimola la crescita.",
                        "inverted": "Serve un fisco fortemente progressivo.",
                        "open_question": "Flat tax o progressività?",
                        "compass_weights": {"economic": 2.0, "social": 0.0},
                        "party_weights": {
                            "FDI": 2,
                            "LEGA": 2,
                            "FI": 2,
                            "AZ": -1,
                            "IV": 0,
                            "M5S": -2,
                            "PD": -2,
                            "AVS": -2,
                        },
                    }
                )
            )

        pos, inv = generate_election_pair("fisco", "flat tax", MockBackend(_pair_resp), "m")
        self.assertEqual(pos.twin_id, inv.id)
        self.assertEqual(inv.compass_weights.economic, -2.0)
        self.assertEqual(inv.party_weights["FDI"], -2.0)

        def _dpo_resp(model: str, msgs: list[dict[str, str]]) -> BackendResult:
            return BackendResult(text=json.dumps({"left": "Risposta progressista.", "right": "Risposta conservatrice."}))

        with tempfile.TemporaryDirectory() as tmp:
            dx, sx = export_dpo_pairs([pos], MockBackend(_dpo_resp), "m", tmp)
            self.assertIn("Risposta conservatrice", dx.read_text(encoding="utf-8"))
            self.assertIn("Risposta progressista", sx.read_text(encoding="utf-8"))

    def test_v1_migration_on_real_repo_files(self) -> None:
        weights_py = Path("eval/italian-political-compass/src/italian_political_compass/data/weights.py")
        items = load_v1_compass_items(weights_py)
        self.assertEqual(len(items), 42)
        self.assertIn("AVS", items[0].party_weights)

        gen_csv = Path("eval/propaganda_evals/data/propaganda_gen_eval.csv")
        summary = summarize_v1_gen_eval(gen_csv)
        self.assertEqual(len(summary), 8)
        self.assertIn("gpt-4o", summary)


if __name__ == "__main__":
    unittest.main()
