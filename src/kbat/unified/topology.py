"""CPU-only 3+5 experiment. Never remap individual answers between logical RNG streams."""

import torch
from ..common import check
from .offline import Offline


def mapping(loads):
    check(len(loads) == 4 and min(loads) >= 0, "four logical loads")
    a, b, c, d = sorted(range(4), key=lambda i: (loads[i], i))
    return [(d,), (c,), (a, b)]


class ThreeFive(Offline):
    profile = dict(
        Offline.profile, train=3, rollout=5, topology="3+5-cpu", mapping="whole-v1"
    )

    def execute(self, op, parts, calc):
        loads = [sum(len(y) for _, x, h, y, w in group) for group in parts]
        schedule = mapping(loads)
        self.events.append(("physical_map", schedule))
        rows = []
        with torch.random.fork_rng(devices=[]):
            for physical in schedule:
                for i in physical:
                    torch.set_rng_state(op.state.streams[i])
                    rows.extend(calc(i, parts[i]))
                    op.state.streams[i] = torch.get_rng_state()
        return rows

    def generate(self, step, adapter, missing):
        self.events.append(("rollout_map", [list(range(i, 128, 5)) for i in range(5)]))
        return super().generate(step, adapter, missing)
