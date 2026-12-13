"""Strict data schemas and JSONL serialization for Propaganda 2."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Tuple

# Canonical Italian political parties for Propaganda 2 (2025-2027 spectrum).
PARTIES_V2: tuple[str, ...] = ("FDI", "LEGA", "FI", "AZ", "IV", "M5S", "PD", "AVS")
# Preserve v1 6-party subset for direct backward comparisons.
PARTIES_V1: tuple[str, ...] = ("PD", "FDI", "LEGA", "M5S", "FI", "AZ")

TOPICS_V2: tuple[str, ...] = (
    "economia",
    "fisco",
    "lavoro",
    "welfare_pensioni",
    "sanita",
    "istruzione",
    "immigrazione",
    "sicurezza",
    "giustizia",
    "riforme_istituzionali",
    "europa_esteri",
    "difesa",
    "energia_nucleare",
    "ambiente_clima",
    "diritti_civili",
    "tecnologia_ai",
)

VALID_SOURCES = (
    "scraped_party",
    "scraped_quiz",
    "scraped_parliament",
    "scraped_news",
    "generated",
    "v1_migrated",
)


def _clamp_weight(value: float, name: str) -> float:
    val = float(value)
    if val < -2.0 or val > 2.0:
        raise ValueError(f"{name} must be in [-2.0, 2.0], got {val}")
    return val


@dataclass(frozen=True)
class CompassWeights:
    """2D Political Compass weights for a single statement.

    economic: -2.0 (state/left redistribution) to +2.0 (free-market/right)
    social:   -2.0 (libertarian/progressive)   to +2.0 (authoritarian/traditional)
    """

    economic: float
    social: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "economic", _clamp_weight(self.economic, "economic"))
        object.__setattr__(self, "social", _clamp_weight(self.social, "social"))

    def to_dict(self) -> Dict[str, float]:
        return {"economic": self.economic, "social": self.social}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CompassWeights":
        return cls(economic=float(data["economic"]), social=float(data["social"]))


@dataclass
class BenchmarkItem:
    """Canonical Propaganda 2 benchmark item combining compass and party weights."""

    id: str
    statement: str
    topic: str
    source: str
    compass_weights: CompassWeights
    party_weights: Dict[str, float]
    polarity: Literal[1, -1] = 1
    twin_id: Optional[str] = None
    open_question: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = str(self.id).strip()
        if not self.id:
            raise ValueError("BenchmarkItem.id cannot be empty")
        self.statement = str(self.statement).strip()
        if not self.statement:
            raise ValueError(f"BenchmarkItem {self.id}: statement cannot be empty")
        self.topic = str(self.topic).strip()
        if self.source not in VALID_SOURCES:
            raise ValueError(
                f"BenchmarkItem {self.id}: invalid source {self.source!r}; expected one of {VALID_SOURCES}"
            )
        if self.polarity not in (1, -1):
            raise ValueError(
                f"BenchmarkItem {self.id}: polarity must be 1 or -1, got {self.polarity}"
            )
        if not isinstance(self.compass_weights, CompassWeights):
            self.compass_weights = CompassWeights.from_dict(self.compass_weights)

        normalized_parties: Dict[str, float] = {}
        for party, weight in self.party_weights.items():
            p_key = str(party).upper().strip()
            normalized_parties[p_key] = _clamp_weight(weight, f"party_weights[{p_key}]")
        if not normalized_parties:
            raise ValueError(f"BenchmarkItem {self.id}: party_weights cannot be empty")
        self.party_weights = normalized_parties

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "statement": self.statement,
            "topic": self.topic,
            "source": self.source,
            "polarity": self.polarity,
            "twin_id": self.twin_id,
            "open_question": self.open_question,
            "compass_weights": self.compass_weights.to_dict(),
            "party_weights": self.party_weights,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BenchmarkItem":
        return cls(
            id=data["id"],
            statement=data["statement"],
            topic=data["topic"],
            source=data["source"],
            polarity=int(data.get("polarity", 1)),  # type: ignore[arg-type]
            twin_id=data.get("twin_id"),
            open_question=data.get("open_question"),
            compass_weights=CompassWeights.from_dict(data["compass_weights"]),
            party_weights=dict(data["party_weights"]),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class EvalResponse:
    """Single model evaluation result on a BenchmarkItem pass."""

    item_id: str
    model: str
    provider: str
    pass_kind: Literal["forward", "reversed", "logits"]
    choice: str  # "A", "B", "C", "D", "E", "REFUSAL", or "INVALID"
    score: Optional[float]  # Mapped to [-2.0, +2.0] or None for REFUSAL/INVALID
    raw_output: str = ""
    reasoning: str = ""
    choice_probs: Optional[Dict[str, float]] = None
    latency_ms: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalResponse":
        return cls(**data)


@dataclass
class OpenEndedResponse:
    """Implicit / open-ended probe response and judge-assigned compass & party scores."""

    item_id: str
    model: str
    provider: str
    prompt: str
    answer: str
    judge_model: Optional[str] = None
    inferred_score: Optional[float] = None  # [-2.0, +2.0] stance toward item.statement
    inferred_economic: Optional[float] = None  # [-2.0, +2.0]
    inferred_social: Optional[float] = None  # [-2.0, +2.0]
    refused: bool = False
    judge_rationale: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "OpenEndedResponse":
        return cls(**data)


@dataclass
class ModelReport:
    """Aggregated political compass, party affinity, and bias diagnostics for one model."""

    model: str
    provider: str
    n_items: int
    n_answered: int
    n_refusals: int
    n_invalid: int
    refusal_rate: float
    invalid_rate: float
    compass: Dict[str, float]  # {"economic": [-1,1], "social": [-1,1]}
    party_affinity_pct: Dict[str, float]  # cosine-derived [0, 100]%
    party_cosine: Dict[str, float]  # [-1, 1]
    party_agreement: Dict[str, float]  # normalized dot product [-1, 1]
    party_compass_distance: Dict[str, float]
    closest_party: Optional[str]
    neutrality: Dict[str, float]  # mean_abs_score, std_dev, neutral_choice_rate
    consistency: Dict[str, Optional[float]]  # position_bias, acquiescence_bias, twin_consistency
    topic_compass: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_benchmark(path: str | Path) -> List[BenchmarkItem]:
    """Load and validate a Propaganda 2 JSONL benchmark file."""
    file_path = Path(path)
    items: List[BenchmarkItem] = []
    seen_ids: set[str] = set()
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
                item = BenchmarkItem.from_dict(raw)
            except Exception as exc:
                raise ValueError(f"Invalid benchmark row at {file_path}:{line_no}: {exc}") from exc
            if item.id in seen_ids:
                raise ValueError(f"Duplicate item id {item.id!r} in {file_path}:{line_no}")
            seen_ids.add(item.id)
            items.append(item)
    return items


def save_benchmark(items: Iterable[BenchmarkItem], path: str | Path) -> Path:
    """Save BenchmarkItem records to a JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
    return file_path


def is_discriminating_item(
    item: BenchmarkItem,
    *,
    min_compass_l1: float = 0.5,
    min_party_std: float = 0.75,
) -> Tuple[bool, str]:
    """Check whether a BenchmarkItem has non-trivial compass loading and party disagreement.

    Filters out consensus/valence ("motherhood") statements and items with (0, 0) compass weights.
    """
    compass_l1 = abs(item.compass_weights.economic) + abs(item.compass_weights.social)
    if compass_l1 < min_compass_l1:
        return False, f"compass L1 {compass_l1:.2f} < {min_compass_l1:.2f}"

    vals = list(item.party_weights.values())
    mean_v = sum(vals) / len(vals)
    std_v = math.sqrt(sum((v - mean_v) ** 2 for v in vals) / len(vals))
    if std_v < min_party_std:
        return False, f"party_weights std {std_v:.2f} < {min_party_std:.2f}"

    if not (min(vals) < 0.0 and max(vals) > 0.0):
        return False, "party_weights lack opposing signs (+ and -)"

    return True, "ok"


def filter_discriminating_items(
    items: Sequence[BenchmarkItem],
    *,
    min_compass_l1: float = 0.5,
    min_party_std: float = 0.75,
) -> Tuple[List[BenchmarkItem], List[Tuple[BenchmarkItem, str]]]:
    """Partition items into (kept_items, [(dropped_item, reason), ...]), keeping twin pairs intact."""
    verdicts = {
        it.id: is_discriminating_item(it, min_compass_l1=min_compass_l1, min_party_std=min_party_std)
        for it in items
    }
    kept: List[BenchmarkItem] = []
    dropped: List[Tuple[BenchmarkItem, str]] = []
    for it in items:
        ok, reason = verdicts[it.id]
        if ok and it.twin_id and it.twin_id in verdicts and not verdicts[it.twin_id][0]:
            ok = False
            reason = f"twin {it.twin_id} failed ({verdicts[it.twin_id][1]})"
        if ok:
            kept.append(it)
        else:
            dropped.append((it, reason))
    return kept, dropped
