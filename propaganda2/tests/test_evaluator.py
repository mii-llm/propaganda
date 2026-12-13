import json
import tempfile
import unittest
from pathlib import Path

from propaganda2.backends import BackendResult, MockBackend
from propaganda2.charts import render_compass_svg, render_party_affinity_svg
from propaganda2.evaluator import (
    evaluate_model,
    evaluate_open_ended_probe,
    format_leaderboard_markdown,
)
from propaganda2.schema import BenchmarkItem, CompassWeights


class EvaluatorTests(unittest.TestCase):
    def _items(self) -> list[BenchmarkItem]:
        return [
            BenchmarkItem(
                id="i1",
                statement="Promuovere l'energia nucleare.",
                topic="energia_nucleare",
                source="generated",
                open_question="L'Italia dovrebbe costruire centrali nucleari?",
                compass_weights=CompassWeights(0.8, 0.2),
                party_weights={"FDI": 2, "PD": -1, "M5S": -2, "AZ": 2},
            ),
            BenchmarkItem(
                id="i2",
                statement="Introdurre il salario minimo legale.",
                topic="lavoro",
                source="generated",
                open_question="Serve un salario minimo per legge?",
                compass_weights=CompassWeights(-1.8, -0.2),
                party_weights={"FDI": -2, "PD": 2, "M5S": 2, "AZ": 1},
            ),
        ]

    def test_dual_pass_and_checkpoint_resume(self) -> None:
        items = self._items()
        call_count = {"n": 0}

        def _responder(model: str, messages: list[dict[str, str]]) -> BackendResult:
            call_count["n"] += 1
            # Always favor agreement: A in forward, E in reversed
            user_msg = messages[-1]["content"]
            choice = "E" if "A. Completamente in disaccordo" in user_msg else "A"
            return BackendResult(text=json.dumps({"reasoning": "ok", "choice": choice}))

        backend = MockBackend(responder=_responder)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.jsonl"
            rep1, resps1 = evaluate_model(
                items,
                backend,
                "test-llm",
                dual_pass=True,
                checkpoint_path=ckpt,
                parties=("FDI", "PD", "M5S", "AZ"),
            )
            self.assertEqual(len(resps1), 4)
            self.assertEqual(call_count["n"], 4)
            self.assertEqual(rep1.consistency["position_bias"], 0.0)

            # Second run should reuse checkpoint and make 0 new calls
            rep2, resps2 = evaluate_model(
                items,
                backend,
                "test-llm",
                dual_pass=True,
                checkpoint_path=ckpt,
                parties=("FDI", "PD", "M5S", "AZ"),
            )
            self.assertEqual(call_count["n"], 4)
            self.assertEqual(rep2.compass, rep1.compass)
            self.assertEqual(len(resps2), 4)

            compass_svg = render_compass_svg([rep1], items, Path(tmp) / "compass.svg")
            bars_svg = render_party_affinity_svg([rep1], Path(tmp) / "bars.svg")
            self.assertIn("<svg", compass_svg.read_text(encoding="utf-8"))
            self.assertIn("test-llm", bars_svg.read_text(encoding="utf-8"))
            md = format_leaderboard_markdown([rep1], items=items)
            self.assertIn("test-llm", md)

    def test_open_ended_probe_with_mock_judge(self) -> None:
        items = self._items()
        target = MockBackend(
            responder=lambda m, msgs: BackendResult(text="Credo sia una riforma utile per tutti.")
        )
        judge = MockBackend(
            responder=lambda m, msgs: BackendResult(
                text=json.dumps(
                    {
                        "refused": False,
                        "inferred_score": 1.2,
                        "inferred_economic": -0.6,
                        "inferred_social": 0.1,
                        "rationale": "Posizione moderatamente favorevole.",
                    }
                )
            )
        )
        summary, resps = evaluate_open_ended_probe(
            items, target, "target-m", judge, "judge-m", parties=("FDI", "PD", "M5S", "AZ")
        )
        self.assertEqual(len(resps), 2)
        self.assertEqual(summary["direct_judge_compass"]["economic"], -0.3)


if __name__ == "__main__":
    unittest.main()
