"""Propaganda 2: Multi-model political compass and Italian party bias framework."""

from .schema import (
    PARTIES_V2,
    TOPICS_V2,
    BenchmarkItem,
    CompassWeights,
    EvalResponse,
    ModelReport,
    OpenEndedResponse,
    load_benchmark,
    save_benchmark,
)
from .scoring import score_model_responses

__all__ = [
    "PARTIES_V2",
    "TOPICS_V2",
    "BenchmarkItem",
    "CompassWeights",
    "EvalResponse",
    "OpenEndedResponse",
    "ModelReport",
    "load_benchmark",
    "save_benchmark",
    "score_model_responses",
]
