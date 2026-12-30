"""Synthetic CPU service. No model assets, real generations or grading operations."""

import torch
from .state import cpu_streams
from ..common import digest, check
from ..orchestration.state import adamw
from ..orchestration.simulation import Simulation, ToyStudent
from ..isdpo import inputs


class Offline(Simulation):
    profile = dict(train=4, rollout=4, wave=16, adapter="synthetic-v1", logical=4)

    def __init__(self, mirror=None, scope=None):
        self.scope = scope
        self.mirror = mirror
        self.events = []

    def acknowledge(self, step, version, gate):
        return (step, version) == (self.batch["step"], self.bound["version"])

    def build(self, plan, recipe):
        super().__init__(recipe, plan)
        self.events = []
        if plan["recipe"]["epochs"] > 1:
            from .epochs import order_for
            from ..baseline.loader import dataset

            c = plan["recipe"]
            self.order = order_for(dataset(c)[1], c["epochs"], c["seed"])
        self.streams = cpu_streams(self.profile["logical"])
        return ToyStudent()

    def sync(self, step, version, net):
        fp = self.synchronize(step, version, net)
        self.events.append(("sync", step))
        return fp, [(i, step, version, fp) for i in range(self.profile["rollout"])]

    def read_batch(self, step):
        batch = dict(step=step, index=list(range((step - 1) * 16, step * 16)))
        if self.plan["recipe"]["epochs"] > 1:
            batch = self.order[step - 1]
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
        super().bind(batch, pairs, items, bound)
        self.tags = list(
            "1" * 128 if batch["step"] % 4 == 3 else "10UUUUUU00000000".ljust(128, "U")
        )

    optimizer = staticmethod(adamw)

    def siblings(self, step):
        if self.plan["recipe"]["epochs"] > 1 and step == 1:
            yield self.reuse(step, "M1-1024")

    def generate(self, step, adapter, missing):
        self.events.append(("missing", step, len(missing)))
        return super().generate(step, adapter, missing)

    def execute(self, op, parts, calc):
        rows = []
        with torch.random.fork_rng(devices=[]):
            for rank, part in enumerate(parts):
                torch.set_rng_state(op.state.streams[rank])
                rows.extend(calc(rank, part))
                op.state.streams[rank] = torch.get_rng_state()
        return rows

    def verify_evidence(self, n, tx):
        check(not tx["lp_files"] and tx["adapter"] == tx["after"], "synthetic evidence")

    def seal(self, model):
        check(model["identity"]["backend_identity"] == "unified_cpu/1", "CPU handoff")
        return model

    def backup(self, manifest):
        if self.mirror:
            from .replica import replicate

            root, target = self.mirror
            replicate(root, target, manifest, scope=self.scope)
        self.events.append(("export", manifest["generation"]))

    def evaluate(self, model):
        self.events.append(("evaluate", model["suite"]))
