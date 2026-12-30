"""Synthetic CPU service. No model assets, real generations or grading operations."""

from ..common import digest, check
from ..orchestration.simulation import Simulation, ToyStudent
from ..isdpo import inputs


class Offline(Simulation):
    profile = dict(train=4, rollout=4, wave=16, adapter="synthetic-v1", logical=4)

    def __init__(self):
        self.events = []

    def acknowledge(self, step, version, gate):
        return (step, version) == (self.batch["step"], self.bound["version"])

    def build(self, plan, recipe):
        super().__init__(recipe, plan)
        self.events = []
        self.bound = {}
        return ToyStudent()

    def sync(self, step, version, net):
        fp = self.synchronize(step, version, net)
        self.events.append(("sync", step))
        return fp, [(i, step, version, fp) for i in range(self.profile["rollout"])]

    def read_batch(self, step):
        batch = dict(step=step, index=list(range((step - 1) * 16, step * 16)))
        pairs = []
        for i in batch["index"]:
            row = dict(problem="x" * (i % 16 + 1), verified_solution="demo")
            x, h = inputs.encode(self, row, self.plan["recipe"])
            pairs.append((x, x if self.recipe.zero == "SKIP_ZERO" else h))
        roster = [
            dict(
                step=step,
                slot=j,
                seed=100000 + (step - 1) * 128 + j,
                prompt_sha=digest(pairs[j // 8][0]),
            )
            for j in range(128)
        ]
        return batch, pairs, roster

    def bind(self, batch, pairs, items, bound):
        self.batch, self.pairs, self.items, self.bound = batch, pairs, items, bound
        self.tags = list(
            "1" * 128 if batch["step"] % 4 == 3 else "10UUUUUU00000000".ljust(128, "U")
        )

    def siblings(self, step):
        return ()

    def generate(self, step, adapter, missing):
        check(adapter == self.fp, "stale rollout")
        self.events.append(("missing", step, len(missing)))
        out = {}
        for j, x in missing.items():
            sample = self.sample(x, step)
            raw = dict(
                key=x.key,
                adapter=adapter,
                ids=digest(sample["record"]["token_ids"]),
                prompt=digest(x.prompt),
                lp=[-6.0, -21.0],
                source="vllm_v1_raw",
            )
            out[j] = dict(sample=sample, claimed=True, raw=raw)
        return out

    def backup(self, manifest):
        self.events.append(("export", manifest["generation"]))

    def evaluate(self, model):
        self.events.append(("evaluate", model["suite"]))
