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
    """Capabilities required for one batch, shared by static fixtures and live workers."""

    profile: dict
    buffer: object
    behavior_version: str

    def read_batch(self, step): ...
    def bind(self, batch, pairs, items, bound): ...
    def reuse(self, step, arm): ...
    def siblings(self, step): ...
    def generate(self, step, adapter, missing) -> dict: ...
    def score(self, step, items, delivery: Rollout) -> dict: ...
    def auto_sha(self, step): ...
    def prefill(self, rank, fp, requests) -> list: ...
    def record_probabilities(self, items, delivery, lp, sources) -> dict: ...
    def execute(self, op, parts, calc): ...
    def acknowledge(self, step, version, report): ...


class TrainingRuntime(Runtime, Protocol):
    """A job requires explicit storage, model, optimizer, RNG and handoff adapters."""

    streams: list

    def build(self, plan, recipe): ...
    def optimizer(self, ps, c): ...
    def sync(self, step, version, net): ...
    def verify_evidence(self, n, tx): ...
    def backup(self, manifest): ...
    def seal(self, model): ...
    def evaluate(self, model): ...


class RankExecutor(Protocol):
    def __call__(self, partitions, calculate):
        """Return per-slot records. Replicas must use the same initial weights and EMA."""
        ...


def logical_ranks(partitions, calculate):
    """Sequential CPU reference. Never reorder within a logical rank."""
    return [
        row for rank, part in enumerate(partitions) for row in calculate(rank, part)
    ]
