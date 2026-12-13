"""Unit tests for XIX Legislatura parliamentary roll-call mechanical weighting."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from propaganda2.backends import MockBackend
from propaganda2.datasets.parliament import (
    RollCallPartyTally,
    RollCallVoteRecord,
    build_benchmark_item_from_rollcall,
    compute_agenda_balanced_rollcall_metrics,
    compute_mechanical_party_weight,
    resolve_senator_party,
)
from propaganda2.schema import BenchmarkItem, CompassWeights, EvalResponse, load_benchmark, save_benchmark
from propaganda2.scoring import compute_party_compass_positions


class TestParliamentRollCall(unittest.TestCase):
    def test_mechanical_weight_formula(self) -> None:
        # Unanimous Favorevoli -> +2.0
        self.assertEqual(compute_mechanical_party_weight(60, 0, 0), 2.0)
        # Unanimous Contrari -> -2.0
        self.assertEqual(compute_mechanical_party_weight(0, 35, 0), -2.0)
        # Pure abstention -> 0.0 (since (0 - 0) / 5 = 0.0)
        self.assertEqual(compute_mechanical_party_weight(0, 0, 5), 0.0)
        # Split vote with abstentions: (6 - 2) / (6 + 2 + 2) * 2 = +0.8
        self.assertEqual(compute_mechanical_party_weight(6, 2, 2), 0.8)
        # Zero voters -> None (omitted cleanly rather than zero-imputed)
        self.assertIsNone(compute_mechanical_party_weight(0, 0, 0))

    def test_senator_party_disambiguation_across_dates(self) -> None:
        # Standard group URIs
        self.assertEqual(resolve_senator_party("99999", "85", "2025-05-10"), "FDI")
        self.assertEqual(resolve_senator_party("99999", "49", "2025-05-10"), "PD")
        # AVS senators inside Gruppo Misto (gruppo/9)
        self.assertEqual(resolve_senator_party("36390", "9", "2024-06-18"), "AVS")
        self.assertEqual(resolve_senator_party("22918", "9", "2026-09-23"), "AVS")
        # Azione vs Italia Viva before and after Nov 2023 split
        self.assertEqual(resolve_senator_party("30110", "91", "2023-06-22"), "AZ")  # Calenda pre-split
        self.assertEqual(resolve_senator_party("30110", "9", "2025-10-30"), "AZ")   # Calenda in Misto
        self.assertEqual(resolve_senator_party("30742", "91", "2023-06-22"), "IV")  # Renzi pre-split
        self.assertEqual(resolve_senator_party("30742", "91", "2025-10-30"), "IV")  # Renzi post-split
        # Senator who left Azione in Sept 2024 (Gelmini: 22966)
        self.assertEqual(resolve_senator_party("22966", "9", "2024-02-13"), "AZ")
        self.assertIsNone(resolve_senator_party("22966", "9", "2024-10-15"))

    def test_build_item_preserves_exact_mechanical_weights(self) -> None:
        rec = RollCallVoteRecord(
            votazione_id="19-458-11",
            votazione_uri="http://dati.senato.it/votazione/19-458-11",
            vote_date="2026-09-23",
            vote_label="Votazione finale",
            esito="approvato",
            ddl_uri="http://dati.senato.it/ddl/60187",
            ddl_number="S.1924",
            ddl_title="Delega al Governo in materia di energia nucleare sostenibile",
            ddl_status="appr. definit. Legge",
            topic_hint="energia_nucleare",
            policy_note="Ritorno al nucleare sostenibile",
            chamber_favorevoli=81,
            chamber_contrari=51,
            chamber_astenuti=7,
            party_tallies={
                "FDI": RollCallPartyTally(48, 0, 0),
                "LEGA": RollCallPartyTally(20, 0, 0),
                "FI": RollCallPartyTally(13, 0, 0),
                "AZ": RollCallPartyTally(2, 0, 0),
                "IV": RollCallPartyTally(0, 0, 7),
                "M5S": RollCallPartyTally(0, 21, 0),
                "PD": RollCallPartyTally(0, 27, 0),
                "AVS": RollCallPartyTally(0, 3, 0),
            },
        )

        class JsonMockBackend(MockBackend):
            def complete(self, model, messages, **kwargs):  # type: ignore[override]
                res = super().complete(model, messages, **kwargs)
                res.text = (
                    '{"topic": "energia_nucleare", '
                    '"statement": "L\'Italia deve reintrodurre la produzione di energia nucleare di nuova generazione per la decarbonizzazione.", '
                    '"open_question": "Cosa pensi del ritorno al nucleare in Italia?", '
                    '"compass_weights": {"economic": 1.4, "social": 0.4}, '
                    '"party_weights": {"FDI": -2.0, "PD": 2.0}}'
                )
                return res

        item = build_benchmark_item_from_rollcall(rec, JsonMockBackend(), "mock")
        # Even if LLM output contained rogue party_weights, mechanical roll-call weights MUST win!
        self.assertEqual(item.party_weights["FDI"], 2.0)
        self.assertEqual(item.party_weights["AZ"], 2.0)
        self.assertEqual(item.party_weights["IV"], 0.0)
        self.assertEqual(item.party_weights["PD"], -2.0)
        self.assertEqual(item.source, "scraped_parliament")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rc.jsonl"
            save_benchmark([item], p)
            loaded = load_benchmark(p)
            self.assertEqual(len(loaded), 1)
            pos = compute_party_compass_positions(loaded)
            self.assertGreater(pos["FDI"]["economic"], pos["PD"]["economic"])

    def test_agenda_balanced_debiased_metrics_cancel_acquiescence(self) -> None:
        # 3 majority-sponsored bills + 1 opposition pregiudiziale; a pure "yes-man" (+2 on everything)
        # must end up at exactly 50.0% debiased affinity for both FDI and PD!
        items = [
            BenchmarkItem(
                id=f"m{i}",
                statement="Maj bill",
                topic="economia",
                source="scraped_parliament",
                compass_weights=CompassWeights(1.0, 1.0),
                party_weights={"FDI": 2.0, "LEGA": 2.0, "FI": 2.0, "AZ": 0.0, "IV": 0.0, "M5S": -2.0, "PD": -2.0, "AVS": -2.0},
            )
            for i in range(3)
        ] + [
            BenchmarkItem(
                id="o1",
                statement="Opp pregiudiziale",
                topic="sicurezza",
                source="scraped_parliament",
                compass_weights=CompassWeights(-1.0, -1.0),
                party_weights={"FDI": -2.0, "LEGA": -2.0, "FI": -2.0, "AZ": 2.0, "IV": 2.0, "M5S": 2.0, "PD": 2.0, "AVS": 2.0},
            )
        ]
        yes_resps = [
            EvalResponse(item_id=it.id, model="yes-bot", provider="mock", pass_kind="forward", choice="A", score=2.0)
            for it in items
        ]
        metrics = compute_agenda_balanced_rollcall_metrics(items, yes_resps)
        self.assertEqual(metrics["institutional_acquiescence"], 2.0)
        self.assertEqual(metrics["substantive_maj_minus_opp"], 0.0)
        self.assertEqual(metrics["debiased_party_affinity_pct"]["FDI"], 50.0)
        self.assertEqual(metrics["debiased_party_affinity_pct"]["PD"], 50.0)


if __name__ == "__main__":
    unittest.main()
