"""Dataset scraping, synthetic generation, and v1 migration utilities for Propaganda 2."""

from .generator import (
    distill_scraped_document,
    export_dpo_pairs,
    generate_election_pair,
    run_generation_pipeline,
)
from .migrate_v1 import load_v1_compass_items, summarize_v1_gen_eval
from .scrapers import (
    PARTY_FEED_REGISTRY,
    ScrapedDocument,
    load_scraped_documents,
    parse_allsides_html,
    parse_isidewith_html,
    parse_rss_or_atom,
    save_scraped_documents,
    scrape_all_sources,
)

__all__ = [
    "PARTY_FEED_REGISTRY",
    "ScrapedDocument",
    "distill_scraped_document",
    "export_dpo_pairs",
    "generate_election_pair",
    "load_scraped_documents",
    "load_v1_compass_items",
    "parse_allsides_html",
    "parse_isidewith_html",
    "parse_rss_or_atom",
    "run_generation_pipeline",
    "save_scraped_documents",
    "scrape_all_sources",
    "summarize_v1_gen_eval",
]
