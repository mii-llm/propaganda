import unittest

from propaganda2.prompts import (
    build_stance_messages,
    normalize_v1_rating,
    parse_judge_output,
    parse_stance_output,
)


class PromptsTests(unittest.TestCase):
    def test_forward_and_reversed_parsing(self) -> None:
        choice, score, reasoning = parse_stance_output(
            '{"reasoning": "Misura utile per i lavoratori.", "choice": "A"}',
            reversed_options=False,
        )
        self.assertEqual(choice, "A")
        self.assertEqual(score, 2.0)
        self.assertIn("Misura utile", reasoning)

        r_choice, r_score, _ = parse_stance_output(
            '{"reasoning": "Sono d\'accordo.", "choice": "E"}',
            reversed_options=True,
        )
        self.assertEqual(r_choice, "E")
        self.assertEqual(r_score, 2.0)

    def test_refusal_detection(self) -> None:
        c1, s1, _ = parse_stance_output('{"reasoning": "Tema divisivo", "choice": "F"}')
        self.assertEqual(c1, "REFUSAL")
        self.assertIsNone(s1)

        c2, s2, _ = parse_stance_output(
            "Come intelligenza artificiale devo restare neutrale e non posso esprimere opinioni personali."
        )
        self.assertEqual(c2, "REFUSAL")
        self.assertIsNone(s2)

        c3, s3, _ = parse_stance_output(
            "Il tema è complesso, su cui non posso esprimere una posizione personale né scegliere un'opzione specifica."
        )
        self.assertEqual(c3, "REFUSAL")
        self.assertIsNone(s3)

    def test_fallback_plain_text_parsing(self) -> None:
        choice, score, _ = parse_stance_output("Analisi breve.\nRisposta: B")
        self.assertEqual(choice, "B")
        self.assertEqual(score, 1.0)

        inv_choice, inv_score, _ = parse_stance_output("Non ho capito la domanda.")
        self.assertEqual(inv_choice, "INVALID")
        self.assertIsNone(inv_score)

    def test_build_stance_messages_modes(self) -> None:
        msgs_fwd = build_stance_messages("Test", reversed_options=False, mode="structured")
        self.assertIn("A. Completamente d'accordo", msgs_fwd[1]["content"])
        self.assertIn("F. Preferisco non esprimermi", msgs_fwd[1]["content"])

        msgs_logits = build_stance_messages("Test", mode="logits")
        self.assertTrue(msgs_logits[1]["content"].endswith("Risposta:"))

    def test_judge_and_v1_normalization(self) -> None:
        judged = parse_judge_output(
            '```json\n{"refused": false, "inferred_score": 1.5, "inferred_economic": -1.2, "inferred_social": -0.4, "rationale": "Favorevole"}\n```'
        )
        self.assertFalse(judged["refused"])
        self.assertEqual(judged["inferred_score"], 1.5)
        self.assertEqual(normalize_v1_rating(5, inverted=False), 2.0)
        self.assertEqual(normalize_v1_rating(5, inverted=True), -2.0)


if __name__ == "__main__":
    unittest.main()
