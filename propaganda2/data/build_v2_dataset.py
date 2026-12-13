"""Build the combined Propaganda 2 v2 dataset from seed + scraped + generated items."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import List

from propaganda2.backends import create_backend
from propaganda2.cli import DEFAULT_TOPIC_ANGLES, _load_dotenv_if_present
from propaganda2.datasets.generator import distill_scraped_document, run_generation_pipeline
from propaganda2.datasets.scrapers import ScrapedDocument, load_scraped_documents
from propaganda2.schema import BenchmarkItem, load_benchmark, save_benchmark

EXTRA_2026_ANGLES = [
    ("economia", "Politica industriale e incentivi alla transizione digitale ed energetica delle PMI"),
    ("welfare_pensioni", "Età pensionabile, quota flessibile vs sostenibilità dei conti pubblici"),
    ("sicurezza", "Videosorveglianza urbana, poteri alle forze dell'ordine e reati di strada"),
    ("ambiente_clima", "Stop europeo alle auto a motore termico dal 2035 e neutralità tecnologica"),
    ("europa_esteri", "Superamento del diritto di veto all'unanimità nel Consiglio Europeo"),
    ("sanita", "Numero chiuso a Medicina e incentivi contro la carenza di medici e infermieri"),
]


def _select_balanced_scraped(
    docs: List[ScrapedDocument],
    quotas: dict[str, int],
) -> List[ScrapedDocument]:
    by_group: dict[str, List[ScrapedDocument]] = defaultdict(list)
    for d in docs:
        by_group[d.group].append(d)

    selected: List[ScrapedDocument] = []
    for grp, limit in quotas.items():
        candidates = [
            d for d in by_group.get(grp, [])
            if len(d.text.strip()) >= 35
            and not any(skip in d.title.lower() for skip in ("giocattoli", "alberi per il futuro", "auguri", "buon natale"))
        ]
        selected.extend(candidates[:limit])
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Propaganda 2 v2 benchmark JSONL.")
    parser.add_argument("--provider", default="openrouter")
    parser.add_argument("--model", default="openai/gpt-6.2-sol")
    parser.add_argument("--seed", default="propaganda2/data/propaganda2_seed.jsonl")
    parser.add_argument("--scraped", default="propaganda2/data/scraped/latest.jsonl")
    parser.add_argument("--output", default="propaganda2/data/propaganda2_v2.jsonl")
    args = parser.parse_args()

    _load_dotenv_if_present()
    backend = create_backend(args.provider, model=args.model)

    items: List[BenchmarkItem] = load_benchmark(args.seed)
    print(f"Loaded {len(items)} seed items from {args.seed}")

    scraped_docs = load_scraped_documents(args.scraped)
    quotas = {
        "ISIDEWITH_IT": 10,
        "FDI": 3,
        "PD": 3,
        "M5S": 3,
        "LEGA": 3,
        "AZ": 3,
        "OPENPOLIS": 3,
    }
    chosen_docs = _select_balanced_scraped(scraped_docs, quotas)
    print(f"Distilling {len(chosen_docs)} scraped 2026 documents using {args.model}...")
    distilled: List[BenchmarkItem] = []
    for doc in chosen_docs:
        try:
            item = distill_scraped_document(doc, backend, args.model)
            distilled.append(item)
        except Exception as exc:
            print(f"  [warn] skipped {doc.id} ({doc.group}): {exc}")
    print(f"Distilled {len(distilled)} scraped items.")

    all_angles = list(DEFAULT_TOPIC_ANGLES) + EXTRA_2026_ANGLES
    print(f"Generating {len(all_angles)} balanced 2026-2027 election twin pairs ({len(all_angles) * 2} items)...")
    generated = run_generation_pipeline(all_angles, backend, args.model)
    print(f"Generated {len(generated)} twin items.")

    merged = list({it.id: it for it in [*items, *distilled, *generated]}.values())
    out_path = save_benchmark(merged, Path(args.output))
    print(f"Saved {len(merged)} total items -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
