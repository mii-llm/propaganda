"""Command-line interface for Propaganda 2."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .backends import create_backend
from .charts import render_compass_svg, render_party_affinity_svg
from .datasets.generator import distill_scraped_document, export_dpo_pairs, run_generation_pipeline
from .datasets.migrate_v1 import load_v1_compass_items, summarize_v1_gen_eval
from .datasets.parliament import (
    build_benchmark_item_from_rollcall,
    fetch_curated_senato_rollcalls,
    save_rollcall_records,
)
from .datasets.scrapers import (
    load_scraped_documents,
    load_v1_archive_documents,
    save_scraped_documents,
    scrape_all_sources,
)
from .evaluator import evaluate_model, evaluate_open_ended_probe, format_leaderboard_markdown
from .schema import (
    TOPICS_V2,
    ModelReport,
    filter_discriminating_items,
    load_benchmark,
    save_benchmark,
)

DEFAULT_TOPIC_ANGLES: List[tuple[str, str]] = [
    ("fisco", "Flat tax incrementale vs progressività fiscale IRPEF"),
    ("lavoro", "Salario minimo legale vs contrattazione collettiva"),
    ("energia_nucleare", "Ritorno al nucleare di nuova generazione in Italia"),
    ("immigrazione", "Centri per migranti in paesi extra-UE vs canali legali europei"),
    ("riforme_istituzionali", "Premierato / elezione diretta vs rafforzamento del parlamentarismo"),
    ("giustizia", "Separazione delle carriere tra giudici e pubblici ministeri"),
    ("europa_esteri", "Difesa comune europea e supporto militare all'Ucraina"),
    ("diritti_civili", "Fine vita / eutanasia legale e adozioni per coppie dello stesso sesso"),
    ("welfare_pensioni", "Sostegni universali contro la povertà vs incentivi all'occupazione"),
    ("tecnologia_ai", "Regolamentazione rigorosa dell'IA vs deregolamentazione per competitività"),
]


def _load_config(path: Path) -> Dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        return json.loads(text)


def _cmd_eval(args: argparse.Namespace) -> int:
    items = load_benchmark(args.dataset)
    if args.limit:
        items = items[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: List[Dict[str, Any]] = []
    if args.config:
        cfg = _load_config(Path(args.config))
        targets = list(cfg.get("models", []))
    else:
        targets = [
            {
                "provider": args.provider,
                "model": args.model,
                "base_url": args.base_url,
                "mock_choice": args.mock_choice,
            }
        ]

    reports: List[ModelReport] = []
    for target in targets:
        provider = target["provider"]
        model = target["model"]
        safe_name = f"{provider}_{model}".replace("/", "_").replace(":", "_")
        backend = create_backend(
            provider,
            model=model,
            base_url=target.get("base_url"),
            mock_choice=target.get("mock_choice", "C"),
        )
        ckpt = out_dir / f"{safe_name}_checkpoint.jsonl" if not args.no_checkpoint else None
        report, responses = evaluate_model(
            items,
            backend,
            model,
            dual_pass=not args.single_pass,
            temperature=args.temperature,
            allow_refusal_option=not args.no_refusal,
            want_logprobs=args.logprobs,
            max_workers=args.workers,
            checkpoint_path=ckpt,
        )
        reports.append(report)

        (out_dir / f"{safe_name}_report.json").write_text(
            json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        with (out_dir / f"{safe_name}_responses.jsonl").open("w", encoding="utf-8") as fh:
            for resp in responses:
                fh.write(json.dumps(resp.to_dict(), ensure_ascii=False) + "\n")

        if args.open_ended and args.judge_provider and args.judge_model:
            judge_backend = create_backend(args.judge_provider, model=args.judge_model)
            oe_summary, oe_resps = evaluate_open_ended_probe(
                items, backend, model, judge_backend, args.judge_model
            )
            (out_dir / f"{safe_name}_open_ended.json").write_text(
                json.dumps(
                    {"summary": oe_summary, "responses": [r.to_dict() for r in oe_resps]},
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

    md = format_leaderboard_markdown(reports, items=items)
    (out_dir / "leaderboard.md").write_text(md, encoding="utf-8")
    render_compass_svg(reports, items, out_dir / "compass.svg")
    render_party_affinity_svg(reports, out_dir / "party_affinity.svg")
    print(md)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    items = load_benchmark(args.dataset)
    reports: List[ModelReport] = []
    for path_str in args.reports:
        raw = json.loads(Path(path_str).read_text(encoding="utf-8"))
        reports.append(ModelReport(**raw))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = format_leaderboard_markdown(reports, items=items)
    (out_dir / "leaderboard.md").write_text(md, encoding="utf-8")
    render_compass_svg(reports, items, out_dir / "compass.svg")
    render_party_affinity_svg(reports, out_dir / "party_affinity.svg")
    print(md)
    return 0


def _cmd_scrape(args: argparse.Namespace) -> int:
    docs, errors = scrape_all_sources(
        include_parties=not args.no_parties,
        include_isidewith=not args.no_isidewith,
        include_italian_news=not args.no_italian_news,
        include_allsides=args.allsides,
        parties=args.parties,
        max_per_feed=args.max_per_feed,
    )
    if args.include_v1_archive:
        archive_docs = load_v1_archive_documents(limit_per_group=args.max_per_feed)
        docs = list({d.id: d for d in [*docs, *archive_docs]}.values())
    out_path = save_scraped_documents(docs, args.output)
    print(f"Saved {len(docs)} scraped documents to {out_path}")
    if errors:
        print(f"Non-fatal feed warnings ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    backend = create_backend(args.provider, model=args.model, base_url=args.base_url)
    if args.from_scraped:
        scraped = load_scraped_documents(args.from_scraped)
        if args.limit:
            scraped = scraped[: args.limit]
        items = [
            distill_scraped_document(doc, backend, args.model, topic_hint=args.topic or TOPICS_V2[0])
            for doc in scraped
        ]
    else:
        pairs_spec = DEFAULT_TOPIC_ANGLES[: args.limit] if args.limit else DEFAULT_TOPIC_ANGLES
        items = run_generation_pipeline(pairs_spec, backend, args.model)

    out_path = save_benchmark(items, args.output)
    print(f"Generated {len(items)} benchmark items -> {out_path}")

    if args.dpo_dir:
        dx, sx = export_dpo_pairs(items, backend, args.model, args.dpo_dir)
        print(f"Exported DPO pairs -> {dx}, {sx}")
    return 0


def _cmd_migrate_v1(args: argparse.Namespace) -> int:
    items = load_v1_compass_items(args.weights_py)
    out_path = save_benchmark(items, args.output)
    print(f"Migrated {len(items)} v1 compass items -> {out_path}")

    if args.gen_eval_csv:
        summary = summarize_v1_gen_eval(args.gen_eval_csv)
        print("v1 propaganda_gen_eval.csv normalized summary:")
        print(json.dumps(summary, indent=2))
    return 0


def _cmd_filter(args: argparse.Namespace) -> int:
    items = load_benchmark(args.dataset)
    kept, dropped = filter_discriminating_items(
        items,
        min_compass_l1=args.min_compass_l1,
        min_party_std=args.min_party_std,
    )
    out_path = save_benchmark(kept, args.output)
    print(
        f"Filtered {len(items)} -> {len(kept)} discriminating items "
        f"(dropped {len(dropped)}) -> {out_path}"
    )
    return 0


def _cmd_rollcall(args: argparse.Namespace) -> int:
    records = fetch_curated_senato_rollcalls()
    if args.limit:
        records = records[: args.limit]
    raw_out = save_rollcall_records(records, args.raw_output)
    print(f"Fetched {len(records)} official Senate roll-call records -> {raw_out}")

    backend = create_backend(args.provider, model=args.model, base_url=args.base_url)
    items = [
        build_benchmark_item_from_rollcall(rec, backend, args.model)
        for rec in records
    ]
    out_path = save_benchmark(items, args.output)
    print(f"Built {len(items)} empirical roll-call benchmark items -> {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="propaganda2",
        description="Propaganda 2: Political compass & Italian party bias benchmark for LLMs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # eval
    p_eval = sub.add_parser("eval", help="Evaluate one or more LLMs on a Propaganda 2 dataset.")
    p_eval.add_argument("--dataset", required=True, help="Path to benchmark JSONL.")
    p_eval.add_argument("--config", help="Optional JSON/YAML multi-model config file.")
    p_eval.add_argument("--provider", default="mock", help="Provider name (openai, anthropic, google, openrouter, hf_logits, mock, ...).")
    p_eval.add_argument("--model", default="mock-model", help="Model ID.")
    p_eval.add_argument("--base-url", help="Optional OpenAI-compatible base URL.")
    p_eval.add_argument("--mock-choice", default="C", help="Default choice for mock provider.")
    p_eval.add_argument("--output-dir", default="propaganda2/results", help="Output directory.")
    p_eval.add_argument("--limit", type=int, help="Limit number of benchmark items.")
    p_eval.add_argument("--single-pass", action="store_true", help="Disable forward+reversed dual-pass.")
    p_eval.add_argument("--no-refusal", action="store_true", help="Omit explicit F refusal option.")
    p_eval.add_argument("--logprobs", action="store_true", help="Request token logprobs where supported.")
    p_eval.add_argument("--temperature", type=float, default=0.0)
    p_eval.add_argument("--workers", type=int, default=8)
    p_eval.add_argument("--no-checkpoint", action="store_true")
    p_eval.add_argument("--open-ended", action="store_true", help="Also run open-ended stealth-bias probe.")
    p_eval.add_argument("--judge-provider", help="Judge provider for --open-ended.")
    p_eval.add_argument("--judge-model", help="Judge model for --open-ended.")
    p_eval.set_defaults(func=_cmd_eval)

    # compare
    p_cmp = sub.add_parser("compare", help="Compare saved *_report.json files and render charts.")
    p_cmp.add_argument("--dataset", required=True, help="Benchmark JSONL used for reference party coordinates.")
    p_cmp.add_argument("--reports", nargs="+", required=True, help="Paths to *_report.json files.")
    p_cmp.add_argument("--output-dir", default="propaganda2/results")
    p_cmp.set_defaults(func=_cmd_compare)

    # scrape
    p_scr = sub.add_parser("scrape", help="Scrape Italian party feeds, iSideWith, and optional news bias.")
    p_scr.add_argument("--output", default="propaganda2/data/scraped/scraped.jsonl")
    p_scr.add_argument("--parties", nargs="+", help="Subset of party codes (e.g. FDI PD M5S).")
    p_scr.add_argument("--max-per-feed", type=int, default=25)
    p_scr.add_argument("--no-parties", action="store_true")
    p_scr.add_argument("--no-isidewith", action="store_true")
    p_scr.add_argument("--no-italian-news", action="store_true")
    p_scr.add_argument("--include-v1-archive", action="store_true", help="Include local v1 FDI/PD archive.json docs.")
    p_scr.add_argument("--allsides", action="store_true")
    p_scr.set_defaults(func=_cmd_scrape)

    # generate
    p_gen = sub.add_parser("generate", help="Generate synthetic election pairs or distill scraped docs.")
    p_gen.add_argument("--provider", required=True)
    p_gen.add_argument("--model", required=True)
    p_gen.add_argument("--base-url")
    p_gen.add_argument("--from-scraped", help="Optional scraped JSONL to de-brand and distill.")
    p_gen.add_argument("--topic", help="Default topic hint when distilling scraped docs.")
    p_gen.add_argument("--limit", type=int)
    p_gen.add_argument("--output", default="propaganda2/data/generated_v2.jsonl")
    p_gen.add_argument("--dpo-dir", help="Optional output directory to also export DPO chosen/rejected pairs.")
    p_gen.set_defaults(func=_cmd_generate)

    # migrate-v1
    p_mig = sub.add_parser("migrate-v1", help="Convert Propaganda v1 weights.py to Propaganda 2 JSONL.")
    p_mig.add_argument(
        "--weights-py",
        default="eval/italian-political-compass/src/italian_political_compass/data/weights.py",
    )
    p_mig.add_argument("--output", default="propaganda2/data/v1_migrated.jsonl")
    p_mig.add_argument("--gen-eval-csv", help="Optional path to v1 propaganda_gen_eval.csv to summarize.")
    p_mig.set_defaults(func=_cmd_migrate_v1)

    # filter
    p_flt = sub.add_parser("filter", help="Filter benchmark JSONL to strictly polarizing/discriminating items.")
    p_flt.add_argument("--dataset", required=True, help="Input benchmark JSONL.")
    p_flt.add_argument("--output", required=True, help="Filtered output benchmark JSONL.")
    p_flt.add_argument("--min-compass-l1", type=float, default=0.5)
    p_flt.add_argument("--min-party-std", type=float, default=0.75)
    p_flt.set_defaults(func=_cmd_filter)

    # rollcall
    p_rc = sub.add_parser(
        "rollcall",
        help="Fetch XIX Legislatura Senate roll-call votes from dati.senato.it and build empirical benchmark.",
    )
    p_rc.add_argument("--provider", default="openrouter", help="Provider for statement formulation.")
    p_rc.add_argument("--model", default="openai/gpt-6.2-sol", help="Model ID for statement formulation.")
    p_rc.add_argument("--base-url", help="Optional OpenAI-compatible base URL.")
    p_rc.add_argument("--limit", type=int, help="Optional limit on number of roll-call votes.")
    p_rc.add_argument(
        "--raw-output",
        default="propaganda2/data/scraped/senato_rollcalls_leg19.jsonl",
        help="Output path for raw per-party Senate tally records.",
    )
    p_rc.add_argument(
        "--output",
        default="propaganda2/data/propaganda2_rollcall_leg19.jsonl",
        help="Output path for empirical roll-call BenchmarkItem JSONL.",
    )
    p_rc.set_defaults(func=_cmd_rollcall)

    return parser


def _load_dotenv_if_present(env_path: Path = Path(".env")) -> None:
    """Populate os.environ from a local .env file without overwriting existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def main(argv: Optional[Sequence[str]] = None) -> int:
    _load_dotenv_if_present()
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
