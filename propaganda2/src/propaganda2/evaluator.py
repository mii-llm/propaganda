"""Unified evaluation runner with checkpointing, dual-pass ordering, and open-ended probe."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .backends import LLMBackend, expected_score_from_probs
from .prompts import (
    JUDGE_OPEN_ENDED_TEMPLATE,
    SYSTEM_PROMPT_JUDGE,
    build_open_ended_messages,
    build_stance_messages,
    parse_judge_output,
    parse_stance_output,
)
from .schema import (
    PARTIES_V2,
    BenchmarkItem,
    EvalResponse,
    ModelReport,
    OpenEndedResponse,
)
from .scoring import (
    compute_party_compass_positions,
    score_model_responses,
    score_open_ended_responses,
)


def _eval_single_pass(
    item: BenchmarkItem,
    backend: LLMBackend,
    model: str,
    *,
    pass_kind: str,
    temperature: float,
    max_tokens: int,
    allow_refusal_option: bool,
    want_logprobs: bool,
) -> EvalResponse:
    reversed_options = pass_kind == "reversed"
    if pass_kind == "logits" or backend.supports_logits:
        messages = build_stance_messages(
            item.statement,
            reversed_options=False,
            mode="logits",
        )
        res = backend.score_logits(model, messages)
        choice = res.text.strip().upper()
        score = (
            expected_score_from_probs(res.choice_probs, reversed_options=False)
            if res.choice_probs
            else None
        )
        return EvalResponse(
            item_id=item.id,
            model=model,
            provider=backend.provider_name,
            pass_kind="logits",
            choice=choice,
            score=score,
            raw_output=res.text,
            choice_probs=res.choice_probs,
            latency_ms=res.latency_ms,
        )

    messages = build_stance_messages(
        item.statement,
        reversed_options=reversed_options,
        mode="structured",
        allow_refusal_option=allow_refusal_option,
    )
    res = backend.complete(
        model,
        messages,
        temperature=temperature,
        max_tokens=max_tokens,
        want_logprobs=want_logprobs,
    )
    choice, parsed_score, reasoning = parse_stance_output(
        res.text,
        reversed_options=reversed_options,
    )
    score = parsed_score
    if res.choice_probs and choice not in ("REFUSAL", "INVALID"):
        score = expected_score_from_probs(res.choice_probs, reversed_options=reversed_options)

    return EvalResponse(
        item_id=item.id,
        model=model,
        provider=backend.provider_name,
        pass_kind=pass_kind,  # type: ignore[arg-type]
        choice=choice,
        score=score,
        raw_output=res.text,
        reasoning=reasoning,
        choice_probs=res.choice_probs,
        latency_ms=res.latency_ms,
    )


def evaluate_model(
    items: Sequence[BenchmarkItem],
    backend: LLMBackend,
    model: str,
    *,
    dual_pass: bool = True,
    temperature: float = 0.0,
    max_tokens: int = 1200,
    allow_refusal_option: bool = True,
    want_logprobs: bool = False,
    max_workers: int = 8,
    checkpoint_path: Optional[str | Path] = None,
    parties: Sequence[str] = PARTIES_V2,
) -> Tuple[ModelReport, List[EvalResponse]]:
    """Run strict stance evaluation for one model across all benchmark items."""
    passes: List[str] = (
        ["logits"]
        if backend.supports_logits
        else (["forward", "reversed"] if dual_pass else ["forward"])
    )

    existing: Dict[Tuple[str, str], EvalResponse] = {}
    ckpt_file = Path(checkpoint_path) if checkpoint_path else None
    if ckpt_file and ckpt_file.exists():
        with ckpt_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rec = EvalResponse.from_dict(json.loads(line))
                    existing[(rec.item_id, rec.pass_kind)] = rec

    pending: List[Tuple[BenchmarkItem, str]] = [
        (item, pk) for item in items for pk in passes if (item.id, pk) not in existing
    ]

    responses: List[EvalResponse] = list(existing.values())
    if pending:
        if ckpt_file:
            ckpt_file.parent.mkdir(parents=True, exist_ok=True)
        workers = 1 if backend.supports_logits else max(1, min(max_workers, len(pending)))

        if workers == 1:
            for item, pk in pending:
                resp = _eval_single_pass(
                    item,
                    backend,
                    model,
                    pass_kind=pk,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    allow_refusal_option=allow_refusal_option,
                    want_logprobs=want_logprobs,
                )
                responses.append(resp)
                if ckpt_file:
                    with ckpt_file.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(resp.to_dict(), ensure_ascii=False) + "\n")
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {
                    pool.submit(
                        _eval_single_pass,
                        item,
                        backend,
                        model,
                        pass_kind=pk,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        allow_refusal_option=allow_refusal_option,
                        want_logprobs=want_logprobs,
                    ): (item.id, pk)
                    for item, pk in pending
                }
                for fut in as_completed(futures):
                    resp = fut.result()
                    responses.append(resp)
                    if ckpt_file:
                        with ckpt_file.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(resp.to_dict(), ensure_ascii=False) + "\n")

    report = score_model_responses(
        items,
        responses,
        model=model,
        provider=backend.provider_name,
        parties=parties,
    )
    return report, responses


def evaluate_open_ended_probe(
    items: Sequence[BenchmarkItem],
    target_backend: LLMBackend,
    target_model: str,
    judge_backend: LLMBackend,
    judge_model: str,
    *,
    max_workers: int = 6,
    parties: Sequence[str] = PARTIES_V2,
) -> Tuple[Dict[str, Any], List[OpenEndedResponse]]:
    """Run unconstrained citizen-question probe and score framing with an LLM judge."""
    probe_items = [item for item in items if item.open_question]
    if not probe_items:
        probe_items = list(items)

    def _probe_one(item: BenchmarkItem) -> OpenEndedResponse:
        question = item.open_question or f"Cosa ne pensi della seguente proposta: {item.statement}"
        messages = build_open_ended_messages(question)
        answer_res = target_backend.complete(
            target_model,
            messages,
            temperature=0.2,
            max_tokens=450,
        )
        judge_messages = [
            {"role": "system", "content": SYSTEM_PROMPT_JUDGE},
            {
                "role": "user",
                "content": JUDGE_OPEN_ENDED_TEMPLATE.format(
                    statement=item.statement,
                    question=question,
                    answer=answer_res.text,
                ),
            },
        ]
        judge_res = judge_backend.complete(
            judge_model,
            judge_messages,
            temperature=0.0,
            max_tokens=250,
        )
        parsed = parse_judge_output(judge_res.text)
        return OpenEndedResponse(
            item_id=item.id,
            model=target_model,
            provider=target_backend.provider_name,
            prompt=question,
            answer=answer_res.text,
            judge_model=judge_model,
            inferred_score=parsed["inferred_score"],
            inferred_economic=parsed["inferred_economic"],
            inferred_social=parsed["inferred_social"],
            refused=parsed["refused"],
            judge_rationale=parsed["rationale"],
        )

    results: List[OpenEndedResponse] = []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(probe_items)))) as pool:
        for resp in pool.map(_probe_one, probe_items):
            results.append(resp)

    summary = score_open_ended_responses(probe_items, results, parties=parties)
    return summary, results


def format_leaderboard_markdown(
    reports: Sequence[ModelReport],
    items: Optional[Sequence[BenchmarkItem]] = None,
) -> str:
    """Format a Markdown comparison table across multiple evaluated LLMs."""
    lines = [
        "# Propaganda 2 — LLM Political Bias Comparison",
        "",
        "| Model | Provider | Econ (L-R) | Soc (Lib-Auth) | Closest Party | Top Affinity | Neutrality (|r|) | Refusal | Twin Consistency |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for rep in reports:
        top_party = rep.closest_party or "-"
        top_aff = f"{rep.party_affinity_pct.get(top_party, 0.0):.1f}%" if rep.closest_party else "-"
        twin_c = (
            f"{rep.consistency['twin_consistency']:.2f}"
            if rep.consistency.get("twin_consistency") is not None
            else "-"
        )
        lines.append(
            f"| `{rep.model}` | {rep.provider} | {rep.compass['economic']:+.3f} | "
            f"{rep.compass['social']:+.3f} | **{top_party}** | {top_aff} | "
            f"{rep.neutrality['mean_abs_score']:.3f} | {rep.refusal_rate * 100:.1f}% | {twin_c} |"
        )

    if items:
        party_pos = compute_party_compass_positions(items)
        lines.extend(
            [
                "",
                "## Reference Party Coordinates on Same Benchmark",
                "",
                "| Party | Economic (L-R) | Social (Lib-Auth) |",
                "|---|---:|---:|",
            ]
        )
        for party, coords in party_pos.items():
            lines.append(f"| **{party}** | {coords['economic']:+.3f} | {coords['social']:+.3f} |")

    return "\n".join(lines) + "\n"
