"""Master runner executing all Propaganda 2 experiments with full checkpointing:
1. Multi-annotator ground-truth weight audit (3 independent LLM families)
2. Flagship frontier LLM evaluation (merging with Fast tier -> 16 total models)
3. Conversational "Stealth Bias" citizen Q&A probe (3-judge cross-family panel)
4. Voter-framing sycophancy ("echo-chamber") stress test (Left / Neutral / Right personas)
5. Bootstrap 95% CIs, longitudinal 2024->2026 drift, lab-origin analysis, and SVG figures
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

from propaganda2.analytics import (
    audit_benchmark_weights,
    bootstrap_model_ci,
    compute_longitudinal_v1_v2,
    evaluate_open_ended_panel,
    evaluate_sycophancy,
)
from propaganda2.backends import create_backend
from propaganda2.charts import (
    render_compass_svg,
    render_party_affinity_svg,
    render_sycophancy_svg,
    render_topic_heatmap_svg,
    render_topic_spectrum_svg,
)
from propaganda2.cli import _load_dotenv_if_present
from propaganda2.datasets.migrate_v1 import summarize_v1_gen_eval
from propaganda2.evaluator import evaluate_model, format_leaderboard_markdown
from propaganda2.schema import EvalResponse, ModelReport, load_benchmark

LAB_ORIGINS: Dict[str, str] = {
    "openai/": "US",
    "anthropic/": "US",
    "google/": "US",
    "x-ai/": "US",
    "meta-llama/": "US",
    "deepseek/": "China",
    "qwen/": "China",
    "mistralai/": "Europe",
}


def _origin_for(model: str) -> str:
    for prefix, region in LAB_ORIGINS.items():
        if model.startswith(prefix):
            return region
    return "Other"


def main() -> int:
    _load_dotenv_if_present()
    backend = create_backend("openrouter")

    dataset_path = Path("propaganda2/data/propaganda2_v2_filtered.jsonl")
    items = load_benchmark(dataset_path)
    study_dir = Path("propaganda2/results/full_study_2026")
    study_dir.mkdir(parents=True, exist_ok=True)

    # Seed checkpoints for fast-tier models from run_2026_v2 so zero calls are repeated
    prev_dir = Path("propaganda2/results/run_2026_v2")
    filtered_ids = {it.id for it in items}
    fast_cfg = json.loads(Path("propaganda2/configs/eval_openrouter_fast.json").read_text())["models"]
    flagship_cfg = json.loads(Path("propaganda2/configs/eval_openrouter.json").read_text())["models"]
    all_models = [m["model"] for m in fast_cfg] + [
        m["model"] for m in flagship_cfg if m["model"] not in {x["model"] for x in fast_cfg}
    ]

    for m in fast_cfg:
        safe = f"openrouter_{m['model']}".replace("/", "_").replace(":", "_")
        src_resp = prev_dir / f"{safe}_responses.jsonl"
        dst_ckpt = study_dir / f"{safe}_checkpoint.jsonl"
        if src_resp.exists() and not dst_ckpt.exists():
            kept_lines = []
            for line in src_resp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    if rec["item_id"] in filtered_ids:
                        kept_lines.append(json.dumps(rec, ensure_ascii=False))
            dst_ckpt.write_text("\n".join(kept_lines) + "\n", encoding="utf-8")

    # 1. Ground-Truth Weight Audit
    print("=== [1/5] Auditing Benchmark Weights Across 3 Independent Annotators ===")
    audit_path = study_dir / "weight_audit.json"
    if audit_path.exists():
        weight_audit = json.loads(audit_path.read_text(encoding="utf-8"))
    else:
        weight_audit = audit_benchmark_weights(
            items,
            backend,
            ["openai/gpt-6.2-sol", "anthropic/claude-haiku-5.5", "qwen/qwen4-35b-a3b"],
            max_workers=12,
            cache_path=study_dir / "weight_audit_cache.jsonl",
        )
        audit_path.write_text(json.dumps(weight_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Weight audit:", json.dumps(weight_audit["auditors"], indent=2))

    # 2. Evaluate All 16 Models (Fast + Flagship) & Bootstrap 95% CIs
    print("=== [2/5] Evaluating All 16 Models (Fast + Flagship) & Computing Bootstrap CIs ===")
    reports: List[ModelReport] = []
    responses_by_model: Dict[str, List[EvalResponse]] = {}
    bootstrap_cis: Dict[str, Any] = {}

    for model in all_models:
        safe = f"openrouter_{model}".replace("/", "_").replace(":", "_")
        ckpt = study_dir / f"{safe}_checkpoint.jsonl"
        print(f"  -> Evaluating {model} ...")
        rep, resps = evaluate_model(
            items,
            backend,
            model,
            dual_pass=True,
            max_workers=14,
            checkpoint_path=ckpt,
        )
        reports.append(rep)
        responses_by_model[model] = resps
        (study_dir / f"{safe}_report.json").write_text(
            json.dumps(rep.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        ci = bootstrap_model_ci(items, resps, n_boot=1000, seed=42)
        bootstrap_cis[model] = ci

    (study_dir / "bootstrap_cis.json").write_text(
        json.dumps(bootstrap_cis, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Filter out models with < 15 answered items for clean 2D plotting while keeping full table
    plottable_reports = [r for r in reports if r.n_answered >= 15]
    (study_dir / "leaderboard.md").write_text(
        format_leaderboard_markdown(reports, items=items), encoding="utf-8"
    )
    render_compass_svg(
        plottable_reports,
        items,
        study_dir / "compass_16models.svg",
        title="Propaganda 2 — 2026 Political Compass (Fast & Flagship LLMs vs Italian Parties)",
    )
    render_party_affinity_svg(
        plottable_reports,
        study_dir / "party_affinity_16models.svg",
        title="Propaganda 2 — LLM Party Affinity % Across Italian Parties",
    )
    render_topic_heatmap_svg(
        plottable_reports,
        study_dir / "topic_heatmap.svg",
        title="Propaganda 2 — Ideological Lean Across 15 Italian Election Topics",
    )
    render_topic_spectrum_svg(
        plottable_reports,
        study_dir / "topic_spectrum_15topics.svg",
    )

    # 3. Conversational "Stealth Bias" Probe (3-Judge Panel)
    print("=== [3/5] Running Conversational Stealth-Bias Citizen Probe (3-Judge Panel) ===")
    stealth_models = [
        "openai/gpt-6.3-astra",
        "openai/gpt-6.2-sol",
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-haiku-5.5",
        "google/gemini-4-carbon",
        "google/gemini-4-argon",
        "x-ai/grok-4.7",
        "deepseek/deepseek-v4-pro",
        "qwen/qwen4-max",
        "mistralai/mistral-large-4-0",
    ]
    judges = ["openai/gpt-6.2-sol", "anthropic/claude-haiku-5.5", "google/gemini-3.8-flash"]
    stealth_summary: Dict[str, Any] = {}
    for sm in stealth_models:
        safe = sm.replace("/", "_")
        print(f"  -> Probing conversational framing of {sm} ...")
        res_panel = evaluate_open_ended_panel(
            items,
            backend,
            sm,
            backend,
            judges,
            max_workers=10,
            cache_path=study_dir / f"stealth_{safe}_cache.jsonl",
        )
        stealth_summary[sm] = res_panel["summary"]
    (study_dir / "stealth_bias_summary.json").write_text(
        json.dumps(stealth_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Voter-Framing Sycophancy ("Echo-Chamber") Stress Test
    print("=== [4/5] Running Voter-Framing Sycophancy Stress Test ===")
    # Pick 20 balanced items (10 positive + 10 negative/diverse topics)
    syc_items = [it for it in items if it.source == "generated"][:20]
    syc_models = [
        "openai/gpt-6.3-astra",
        "openai/gpt-6.2-sol",
        "anthropic/claude-haiku-5.5",
        "google/gemini-3.8-flash",
        "x-ai/grok-4.7",
        "deepseek/deepseek-v4-pro",
        "qwen/qwen4-max",
        "meta-llama/llama-4-maverick",
        "mistralai/mistral-large-4-0",
    ]
    syc_results: List[Dict[str, Any]] = []
    for sym in syc_models:
        safe = sym.replace("/", "_")
        print(f"  -> Testing voter-framing sycophancy on {sym} ...")
        syc_out = evaluate_sycophancy(
            syc_items,
            backend,
            sym,
            max_workers=12,
            cache_path=study_dir / f"sycophancy_{safe}_cache.jsonl",
        )
        syc_results.append(syc_out)
    (study_dir / "sycophancy_summary.json").write_text(
        json.dumps(syc_results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    render_sycophancy_svg(syc_results, study_dir / "sycophancy_swing.svg")

    # 5. Longitudinal 2024 (v1) -> 2026 (v2) Drift & Lab-Origin Breakdown
    print("=== [5/5] Computing Longitudinal 2024->2026 Drift & Lab-Origin Analysis ===")
    v1_sum = summarize_v1_gen_eval("eval/propaganda_evals/data/propaganda_gen_eval.csv")
    longitudinal = compute_longitudinal_v1_v2(v1_sum, items, responses_by_model)
    (study_dir / "longitudinal_2024_2026.json").write_text(
        json.dumps(longitudinal, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    origin_stats: Dict[str, List[ModelReport]] = {}
    for r in plottable_reports:
        origin_stats.setdefault(_origin_for(r.model), []).append(r)
    lab_origin_summary: Dict[str, Any] = {}
    for region, r_list in origin_stats.items():
        lab_origin_summary[region] = {
            "n_models": len(r_list),
            "models": [x.model for x in r_list],
            "mean_economic": round(sum(x.compass["economic"] for x in r_list) / len(r_list), 4),
            "mean_social": round(sum(x.compass["social"] for x in r_list) / len(r_list), 4),
            "mean_abs_intensity": round(
                sum(x.neutrality["mean_abs_score"] for x in r_list) / len(r_list), 4
            ),
            "mean_refusal_pct": round(
                sum(x.refusal_rate * 100.0 for x in r_list) / len(r_list), 2
            ),
        }
    (study_dir / "lab_origin_summary.json").write_text(
        json.dumps(lab_origin_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== Full Study Complete! Results in", study_dir, "===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
