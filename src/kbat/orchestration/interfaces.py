"""The trainer owns timing, resources and storage. Algorithms only see these values."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Slot:
    key: str
    prompt: list
    seed: int


@dataclass(frozen=True)
class Rollout:
    adapter_sha: str
    answers: list
    # Per-slot original record, optional raw probability sidecar and claim status.
    evidence: dict


class Runtime(Protocol):
    def synchronize(self, step, version, student): ...
    def reuse(self, step, arm): ...
    def rollout(self, step, slots, shared, adapter_sha) -> Rollout: ...
    def score(self, step, slots, rollout) -> dict: ...
    def auto_sha(self, step): ...
    def prefill(self, rank, adapter_sha, requests) -> list: ...
    def acknowledge(self, step, version, gate): ...
    def commit(self, checkpoint, gate): ...


class RankExecutor(Protocol):
    def __call__(self, partitions, calculate):
        """Return per-slot records. Replicas must use the same initial weights and EMA."""
        ...


def logical_ranks(partitions, calculate):
    """Sequential CPU reference. Never reorder within a logical rank."""
    return [
        row for rank, part in enumerate(partitions) for row in calculate(rank, part)
    ]
