"""CPU feasibility model only. No vLLM sleep or CUDA API is assumed."""

from dataclasses import dataclass
from ..common import check


@dataclass(frozen=True)
class Budget:
    capacity: int = 46068
    reserve: int = 4096
    train: int = 15275
    engine: int = 36791

    def fit(self, train, engine):
        check(
            min(train, engine) >= 0 and train + engine + self.reserve <= self.capacity,
            "residency budget",
        )

    def switch_seconds(
        self,
        *,
        gib,
        bandwidth,
        exposed,
        release,
        rebuild,
        graphs,
        wake,
        communication,
        ack
    ):
        stages = (release, rebuild, graphs, wake, communication, ack)
        check(
            0 < exposed <= 1 and bandwidth > 0 and gib >= 120 and min(stages) >= 0,
            "transfer budget",
        )
        return gib * exposed / bandwidth + sum(stages)


@dataclass
class Cycle:
    budget: Budget
    actor: str
    optimizer: str
    cursor: int = 0
    phase: str = "host"
    kv: int = 0

    def begin(self, acks, train_residual):
        check(
            self.phase == "host"
            and acks == {i: (self.cursor + 1, self.actor) for i in range(8)},
            "stale or partial actor",
        )
        self.budget.fit(train_residual, self.budget.engine)
        self.phase = "rollout"
        self.kv = 1

    def release(self, slots, unfinished, kv_remaining):
        check(
            self.phase == "rollout"
            and len(slots) == 128
            and set(slots) == set(range(128))
            and not unfinished
            and kv_remaining == 0,
            "undrained KV",
        )
        self.phase = "sleep"
        self.kv = 0

    def wake_train(self, engine_residual, optimizer):
        check(
            self.phase == "sleep" and not self.kv and optimizer == self.optimizer,
            "optimizer restore",
        )
        self.budget.fit(self.budget.train, engine_residual)
        self.phase = "train"

    def commit(self, acks, actor, optimizer, host_verified):
        check(
            self.phase == "train"
            and bool(actor and optimizer)
            and host_verified
            and acks == {i: self.cursor + 1 for i in range(8)},
            "incomplete barrier",
        )
        self.actor, self.optimizer = actor, optimizer
        self.cursor += 1
        self.phase = "host"
