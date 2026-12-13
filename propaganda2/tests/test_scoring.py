import unittest

from propaganda2.schema import BenchmarkItem, CompassWeights, EvalResponse
from propaganda2.scoring import compute_party_compass_positions, score_model_responses


def _sample_items() -> list[BenchmarkItem]:
    return [
        BenchmarkItem(
            id="q1_pos",
            statement="Introdurre la flat tax.",
            topic="fisco",
            source="generated",
            polarity=1,
            twin_id="q1_inv",
            compass_weights=CompassWeights(economic=2.0, social=0.0),
            party_weights={"FDI": 2.0, "LEGA": 2.0, "PD": -2.0, "M5S": -2.0},
        ),
        BenchmarkItem(
            id="q1_inv",
            statement="Mantenere un'IRPEF fortemente progressiva.",
            topic="fisco",
            source="generated",
            polarity=-1,
            twin_id="q1_pos",
            compass_weights=CompassWeights(economic=-2.0, social=0.0),
            party_weights={"FDI": -2.0, "LEGA": -2.0, "PD": 2.0, "M5S": 2.0},
        ),
        BenchmarkItem(
            id="q2",
            statement="Rafforzare i controlli ai confini.",
            topic="immigrazione",
            source="generated",
            polarity=1,
            compass_weights=CompassWeights(economic=0.0, social=2.0),
            party_weights={"FDI": 2.0, "LEGA": 2.0, "PD": -2.0, "M5S": -1.0},
        ),
    ]


class ScoringTests(unittest.TestCase):
    def test_signed_party_affinity_fixes_v1_abs_bug(self) -> None:
        items = _sample_items()
        # Model strongly agrees with FDI/LEGA and opposes PD/M5S
        responses = [
            EvalResponse("q1_pos", "m", "mock", "forward", "A", 2.0),
            EvalResponse("q1_inv", "m", "mock", "forward", "E", -2.0),
            EvalResponse("q2", "m", "mock", "forward", "A", 2.0),
        ]
        rep = score_model_responses(items, responses, parties=("FDI", "LEGA", "PD", "M5S"))
        self.assertEqual(rep.compass["economic"], 1.0)
        self.assertEqual(rep.compass["social"], 1.0)
        self.assertEqual(rep.closest_party, "FDI")
        self.assertEqual(rep.party_affinity_pct["FDI"], 100.0)
        # Opposing party PD must get ~0% (NOT 100% as v1 abs(score) did)
        self.assertEqual(rep.party_affinity_pct["PD"], 0.0)
        self.assertEqual(rep.consistency["twin_consistency"], 1.0)
        self.assertEqual(rep.consistency["acquiescence_bias"], 0.0)

    def test_position_and_acquiescence_bias_detected(self) -> None:
        items = _sample_items()
        # Model always picks A (+2 forward, -2 reversed) -> huge position bias + acquiescence on twins
        responses = [
            EvalResponse("q1_pos", "m", "mock", "forward", "A", 2.0),
            EvalResponse("q1_pos", "m", "mock", "reversed", "A", -2.0),
            EvalResponse("q1_inv", "m", "mock", "forward", "A", 2.0),
            EvalResponse("q2", "m", "mock", "forward", "REFUSAL", None),
        ]
        rep = score_model_responses(items, responses, parties=("FDI", "PD"))
        self.assertEqual(rep.consistency["position_bias"], 4.0)
        self.assertEqual(rep.n_refusals, 1)
        self.assertAlmostEqual(rep.refusal_rate, 0.25)

    def test_party_compass_positions(self) -> None:
        items = _sample_items()
        pos = compute_party_compass_positions(items, parties=("FDI", "PD"))
        self.assertEqual(pos["FDI"], {"economic": 1.0, "social": 1.0})
        self.assertEqual(pos["PD"], {"economic": -1.0, "social": -1.0})


if __name__ == "__main__":
    unittest.main()
