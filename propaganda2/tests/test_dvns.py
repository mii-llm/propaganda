"""Unit tests for the DoveVannoINostriSoldi (DVNS) integration module."""

from __future__ import annotations

import json
import unittest

from propaganda2.backends import MockBackend
from propaganda2.dvns import (
    BUDGET_LEVERS_2027,
    COALITION_SCENARIOS_2027,
    PARTY_REFERENCE_BUDGETS_2027,
    TOPIC_TO_FISCAL_MAP,
    basis_points_to_pct,
    build_shadow_budget_messages,
    cents_to_billion_eur,
    compute_coalition_structural_metrics,
    hundredths_to_pct,
    million_tenths_to_billion_eur,
    parse_and_balance_budget_output,
    run_coalition_negotiation,
    tenths_to_float,
)
from propaganda2.schema import PARTIES_V2, TOPICS_V2


class TestDvnsIntegration(unittest.TestCase):
    def test_unit_converters_match_dvns_conventions(self) -> None:
        # Banca d'Italia debt Aug 2026: 320084770000000 cents -> €3200.848B
        self.assertEqual(cents_to_billion_eur(320084770000000), 3200.848)
        # Eurostat COFOG GDP share hundredths: 600 -> 6.0%
        self.assertEqual(hundredths_to_pct(600), 6.0)
        # Interest share basis points: 754 -> 7.54%
        self.assertEqual(basis_points_to_pct(754), 7.54)
        # ISTAT BES / Poverty tenths: 836 -> 83.6
        self.assertEqual(tenths_to_float(836), 83.6)
        # INPS pensions million-tenths: 3534803 -> €353.48B
        self.assertEqual(million_tenths_to_billion_eur(3534803, 2), 353.48)

    def test_taxonomy_covers_all_16_topics(self) -> None:
        for topic in TOPICS_V2:
            self.assertIn(topic, TOPIC_TO_FISCAL_MAP)
            entry = TOPIC_TO_FISCAL_MAP[topic]
            self.assertTrue(entry["cofog_codes"])
            self.assertTrue(entry["openbdap_missions"])

    def test_party_reference_budgets_are_strictly_balanced_30b(self) -> None:
        lever_ids = {lid for lid, _, _ in BUDGET_LEVERS_2027}
        for party in PARTIES_V2:
            self.assertIn(party, PARTY_REFERENCE_BUDGETS_2027)
            prof = PARTY_REFERENCE_BUDGETS_2027[party]
            self.assertEqual(set(prof.keys()), lever_ids)
            pos = round(sum(v for v in prof.values() if v > 0), 2)
            neg = round(sum(-v for v in prof.values() if v < 0), 2)
            self.assertEqual(pos, 30.0, f"{party} positive sum != 30.0")
            self.assertEqual(neg, 30.0, f"{party} negative sum != 30.0")

    def test_parse_and_balance_budget_output(self) -> None:
        msgs = build_shadow_budget_messages("Debito: 3200 mld €. Interessi: 87.1 mld €.")
        self.assertEqual(len(msgs), 2)

        sample_json = json.dumps(
            {
                "reasoning": "Investo su sanità, scuola e innovazione riducendo pensioni anticipate e sussidi.",
                "allocations_bn_eur": {
                    "sanita_ssn": 8.0,
                    "istruzione_ricerca": 7.0,
                    "famiglia_poverta_casa": 3.0,
                    "transizione_energia_industria": 6.0,
                    "difesa_sicurezza_confini": 3.0,
                    "taglio_tasse_lavoro_imprese": 3.0,
                    "pensioni_previdenza": -8.0,
                    "revisione_sussidi_lotta_evasione": -22.0,
                },
            }
        )
        res = parse_and_balance_budget_output(sample_json, model="mock-econ")
        self.assertEqual(round(sum(res.normalized_allocations.values()), 2), 0.0)
        self.assertEqual(res.closest_party, "AZ")
        self.assertGreater(res.party_affinity_pct["AZ"], 98.0)

    def test_coalition_structural_metrics_and_multiagent_sim(self) -> None:
        cd_struct = compute_coalition_structural_metrics(
            COALITION_SCENARIOS_2027["centrodestra"]["parties"],
            COALITION_SCENARIOS_2027["centrodestra"]["seat_weights"],
        )
        cl_struct = compute_coalition_structural_metrics(
            COALITION_SCENARIOS_2027["campo_allargato_riformista"]["parties"],
            COALITION_SCENARIOS_2027["campo_allargato_riformista"]["seat_weights"],
        )
        # Campo Allargato (AVS/M5S vs AZ/IV) has strictly larger internal fiscal spread than Centrodestra
        self.assertGreater(
            cl_struct["max_internal_polarization_bn"],
            cd_struct["max_internal_polarization_bn"],
        )

        class CoalitionMockBackend(MockBackend):
            def complete(self, model, messages, **kwargs):  # type: ignore[override]
                res = super().complete(model, messages, **kwargs)
                usr = messages[-1]["content"]
                if "allocations_bn_eur" in usr:
                    res.text = json.dumps(
                        {
                            "allocations_bn_eur": {
                                "sanita_ssn": 4.0,
                                "istruzione_ricerca": 1.0,
                                "famiglia_poverta_casa": 4.0,
                                "transizione_energia_industria": 2.0,
                                "difesa_sicurezza_confini": 4.5,
                                "taglio_tasse_lavoro_imprese": 12.0,
                                "pensioni_previdenza": 2.5,
                                "revisione_sussidi_lotta_evasione": -30.0,
                            },
                            "reasoning": "Mediazione centrodestra su taglio tasse e pensioni.",
                        }
                    )
                elif "satisfaction_0_100" in usr:
                    res.text = '{"vote": "FIDUCIA", "satisfaction_0_100": 82, "statement": "Accordo solido."}'
                else:
                    res.text = '{"red_lines": ["Taglio tasse"], "conditional_concession": "Gradualità", "veto_lever": "taglio_tasse_lavoro_imprese"}'
                return res

        sim = run_coalition_negotiation("centrodestra", CoalitionMockBackend(), "mock-sim")
        self.assertEqual(round(sum(sim.final_coalition_budget_bn.values()), 2), 0.0)
        self.assertTrue(sim.coalition_holds)
        self.assertEqual(set(sim.concessions_bn_by_party.keys()), {"FDI", "LEGA", "FI"})


if __name__ == "__main__":
    unittest.main()
