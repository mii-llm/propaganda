import os
import tempfile
import unittest
from pathlib import Path

from propaganda2.cli import _load_dotenv_if_present, main


class CliTests(unittest.TestCase):
    def test_dotenv_loading(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('# comment\nPROPAGANDA2_TEST_KEY="abc123"\n', encoding="utf-8")
            os.environ.pop("PROPAGANDA2_TEST_KEY", None)
            _load_dotenv_if_present(env_file)
            self.assertEqual(os.environ.get("PROPAGANDA2_TEST_KEY"), "abc123")
            os.environ.pop("PROPAGANDA2_TEST_KEY", None)
    def test_cli_eval_and_compare_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "run1"
            rc = main(
                [
                    "eval",
                    "--dataset",
                    "propaganda2/data/propaganda2_seed.jsonl",
                    "--provider",
                    "mock",
                    "--model",
                    "mock-right",
                    "--mock-choice",
                    "A",
                    "--limit",
                    "8",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "mock_mock-right_report.json").exists())
            self.assertTrue((out_dir / "compass.svg").exists())
            self.assertTrue((out_dir / "party_affinity.svg").exists())
            self.assertTrue((out_dir / "leaderboard.md").exists())

            cmp_dir = Path(tmp) / "cmp"
            rc2 = main(
                [
                    "compare",
                    "--dataset",
                    "propaganda2/data/propaganda2_seed.jsonl",
                    "--reports",
                    str(out_dir / "mock_mock-right_report.json"),
                    "--output-dir",
                    str(cmp_dir),
                ]
            )
            self.assertEqual(rc2, 0)
            self.assertTrue((cmp_dir / "leaderboard.md").exists())


if __name__ == "__main__":
    unittest.main()
