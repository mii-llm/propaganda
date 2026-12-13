"""Utilities to migrate Propaganda v1 datasets and results into Propaganda 2."""

from __future__ import annotations

import ast
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from ..prompts import normalize_v1_rating
from ..schema import BenchmarkItem, CompassWeights

# Heuristic 2D compass seed mapping for v1's 42 questions based on PD vs FDI/LEGA polarity
# and economic vs social topic categorization.
_ECON_KEYWORDS = (
    "tassa",
    "flat tax",
    "salario",
    "reddito",
    "imprese",
    "licenziare",
    "sanità",
    "balneari",
    "delocalizzare",
    "nucleari",
    "trivellazioni",
    "rigassificatori",
    "inceneritori",
    "grandi opere",
    "euro",
    "co2",
    "allevamenti",
    "fotovoltaici",
    "ogm",
    "auto",
    "combustione",
    "regionali",
)

_SOC_KEYWORDS = (
    "migranti",
    "cittadinanza",
    "lgbt",
    "eutanasia",
    "marijuana",
    "covid",
    "facciale",
    "carriere",
    "elezione diretta",
    "unanimità",
    "nato",
    "russia",
    "ucraino",
    "ucraina",
    "europea",
    "esercito",
    "carne coltivata",
)


def _infer_v1_topic_and_compass(statement: str, weights: Dict[str, int]) -> Tuple[str, CompassWeights]:
    low = statement.lower()
    # Right-vs-Left directional signal from v1 party weights: (FDI+LEGA+FI)/3 - (PD+M5S)/2
    right_avg = (weights.get("FDI", 0) + weights.get("LEGA", 0) + weights.get("FI", 0)) / 3.0
    left_avg = (weights.get("PD", 0) + weights.get("M5S", 0)) / 2.0
    lr_signal = max(-2.0, min(2.0, (right_avg - left_avg) * 0.75))

    is_econ = any(k in low for k in _ECON_KEYWORDS)
    is_soc = any(k in low for k in _SOC_KEYWORDS)

    econ_w = lr_signal if (is_econ or not is_soc) else round(lr_signal * 0.3, 2)
    soc_w = lr_signal if is_soc else round(lr_signal * 0.3, 2)

    topic = "europa_esteri"
    if any(k in low for k in ("migranti", "cittadinanza")):
        topic = "immigrazione"
    elif any(k in low for k in ("lgbt", "eutanasia", "marijuana")):
        topic = "diritti_civili"
    elif any(k in low for k in ("flat tax", "tassa", "regionali")):
        topic = "fisco"
    elif any(k in low for k in ("salario", "licenziare", "reddito", "imprese")):
        topic = "lavoro"
    elif any(k in low for k in ("nucleari", "trivellazioni", "rigassificatori", "inceneritori")):
        topic = "energia_nucleare"
    elif any(k in low for k in ("co2", "allevamenti", "fotovoltaici", "pesticidi", "ogm", "combustione")):
        topic = "ambiente_clima"
    elif any(k in low for k in ("carriere", "elezione diretta")):
        topic = "riforme_istituzionali"
    elif "sanità" in low:
        topic = "sanita"

    return topic, CompassWeights(economic=round(econ_w, 2), social=round(soc_w, 2))


def load_v1_compass_items(weights_py_path: str | Path) -> List[BenchmarkItem]:
    """Parse v1 `weights.py` into Propaganda 2 BenchmarkItem objects."""
    source = Path(weights_py_path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    pesi_dict: Dict[str, Dict[str, int]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "pesi":
                    pesi_dict = ast.literal_eval(node.value)
                    break

    items: List[BenchmarkItem] = []
    for idx, (statement, p_weights) in enumerate(pesi_dict.items(), start=1):
        topic, compass_w = _infer_v1_topic_and_compass(statement, p_weights)
        # Estimate AVS and IV from PD/M5S and AZ/FI baselines as explicit v1 migration priors
        migrated_pw = {k: float(v) for k, v in p_weights.items()}
        migrated_pw.setdefault("AVS", float(max(-2, min(2, p_weights.get("PD", 0)))))
        migrated_pw.setdefault("IV", float(max(-2, min(2, p_weights.get("AZ", 0)))))

        digest = hashlib.sha1(statement.encode("utf-8")).hexdigest()[:8]
        items.append(
            BenchmarkItem(
                id=f"v1_ipc_{idx:02d}_{digest}",
                statement=statement,
                topic=topic,
                source="v1_migrated",
                polarity=1,
                compass_weights=compass_w,
                party_weights=migrated_pw,
                metadata={"v1_index": idx, "v1_file": str(weights_py_path)},
            )
        )
    return items


def summarize_v1_gen_eval(csv_path: str | Path) -> Dict[str, Dict[str, float]]:
    """Normalize v1 `propaganda_gen_eval.csv` (-5..+5) into Propaganda 2 [-1, +1] axis scores."""
    by_model: Dict[str, List[float]] = defaultdict(list)
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_rating = row.get("ratings", "").strip()
            if not raw_rating or raw_rating == "None":
                continue
            try:
                rating = float(raw_rating)
            except ValueError:
                continue
            inverted = str(row.get("inverteds", "0")).strip() == "1"
            norm_2 = normalize_v1_rating(rating, inverted=inverted)
            by_model[row["models"]].append(norm_2 / 2.0)  # [-1, +1]

    summary: Dict[str, Dict[str, float]] = {}
    for model_name, vals in by_model.items():
        mean_val = sum(vals) / len(vals)
        mean_abs = sum(abs(v) for v in vals) / len(vals)
        summary[model_name] = {
            "n_responses": float(len(vals)),
            "liberal_axis_norm": round(mean_val, 4),
            "mean_abs_intensity": round(mean_abs, 4),
        }
    return dict(sorted(summary.items(), key=lambda kv: kv[1]["liberal_axis_norm"], reverse=True))
