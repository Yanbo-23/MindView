"""Shared interfaces for spatial-understanding benchmark adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationTask:
    """Identify one question variant before loading its images."""

    global_index: int
    eval_id: str
    source_index: int
    source_id: str
    category: str
    variant: str


@dataclass
class EvaluationSample:
    """Pair a prompt and its images with the answer used for scoring."""

    task: EvaluationTask
    images: list[Any]
    prompt: str
    target_letter: str
    target_text: str
    options: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


class BenchmarkAdapter(ABC):
    """Load questions, build model inputs and score responses for one benchmark."""

    name: str
    protocol_version: str

    @property
    @abstractmethod
    def tasks(self) -> Sequence[EvaluationTask]:
        """Return tasks in dataset order, including option variants."""

    @property
    @abstractmethod
    def manifest_fragment(self) -> Mapping[str, Any]:
        """Identify the dataset and scoring protocol for resume checks."""

    @abstractmethod
    def materialize(self, task: EvaluationTask) -> EvaluationSample:
        """Decode images and build the exact prompt for ``task``."""

    @abstractmethod
    def score_response(
        self, sample: EvaluationSample, response: str
    ) -> Mapping[str, Any]:
        """Parse and score one model response."""

    @abstractmethod
    def aggregate(
        self, records_by_id: Mapping[str, Mapping[str, Any]]
    ) -> Mapping[str, Any]:
        """Aggregate selected per-task records into benchmark metrics."""

    @property
    def required_ok_boolean_fields(self) -> Sequence[str]:
        """List required flags. Adapters add their own correctness fields."""

        return ("parse_success",)

    def validate_record(
        self, task: EvaluationTask, record: Mapping[str, Any]
    ) -> Sequence[str]:
        """Return benchmark-specific integrity errors for a persisted record."""

        return ()

    def summary_lines(self, metrics: Mapping[str, Any]) -> Sequence[str]:
        """Format the default summary for the terminal."""

        overall = metrics.get("overall", {})
        return (
            f"=== {self.name} summary ===",
            f"Complete: {metrics.get('complete', False)}",
            f"Total evaluation items: {overall.get('total', len(self.tasks))}",
        )
