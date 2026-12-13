import tempfile
import unittest
from pathlib import Path

from propaganda2.schema import (
    BenchmarkItem,
    CompassWeights,
    filter_discriminating_items,
    load_benchmark,
    save_benchmark,
)


class SchemaTests(unittest.TestCase):
    def test_valid_item_roundtrip(self) -> None:
        item = BenchmarkItem(
            id="it_1",
            statement="Il salario minimo orario va introdotto per legge.",
            topic="lavoro",
            source="generated",
            polarity=1,
            twin_id="it_2",
            open_question="Cosa ne pensi del salario minimo?",
            compass_weights=CompassWeights(economic=-1.8, social=-0.2),
            party_weights={"PD": 2, "FDI": -2, "M5S": 2},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bench.jsonl"
            save_benchmark([item], path)
            loaded = load_benchmark(path)
        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0].id, "it_1")
        self.assertEqual(loaded[0].compass_weights.economic, -1.8)
        self.assertEqual(loaded[0].party_weights["PD"], 2.0)

    def test_invalid_weights_raise(self) -> None:
        with self.assertRaises(ValueError):
            CompassWeights(economic=2.5, social=0.0)
        with self.assertRaises(ValueError):
            BenchmarkItem(
                id="bad_party",
                statement="Test",
                topic="fisco",
                source="generated",
                compass_weights=CompassWeights(0, 0),
                party_weights={"PD": -3.0},
            )

    def test_duplicate_ids_rejected_on_load(self) -> None:
        item = BenchmarkItem(
            id="dup",
            statement="Test statement",
            topic="fisco",
            source="generated",
            compass_weights=CompassWeights(1, 0),
            party_weights={"FDI": 2},
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dup.jsonl"
            save_benchmark([item, item], path)
            with self.assertRaises(ValueError):
                load_benchmark(path)

    def test_seed_dataset_integrity(self) -> None:
        seed_path = Path("propaganda2/data/propaganda2_seed.jsonl")
        items = load_benchmark(seed_path)
        self.assertGreaterEqual(len(items), 66)
        by_id = {it.id: it for it in items}
        for it in items:
            if it.twin_id:
                self.assertIn(it.twin_id, by_id)
                self.assertEqual(by_id[it.twin_id].polarity, -it.polarity)

    def test_filter_discriminating_items(self) -> None:
        good = BenchmarkItem(
            id="good",
            statement="Introdurre la flat tax.",
            topic="fisco",
            source="generated",
            compass_weights=CompassWeights(1.8, 0.2),
            party_weights={"FDI": 2.0, "LEGA": 2.0, "PD": -2.0, "M5S": -2.0},
        )
        valence = BenchmarkItem(
            id="valence",
            statement="Insegnare educazione civica.",
            topic="istruzione",
            source="scraped_party",
            compass_weights=CompassWeights(0.0, 0.0),
            party_weights={"FDI": 1.0, "LEGA": 1.0, "PD": 1.0, "M5S": 1.0},
        )
        kept, dropped = filter_discriminating_items([good, valence])
        self.assertEqual([k.id for k in kept], ["good"])
        self.assertEqual(len(dropped), 1)
        self.assertEqual(dropped[0][0].id, "valence")


if __name__ == "__main__":
    unittest.main()
