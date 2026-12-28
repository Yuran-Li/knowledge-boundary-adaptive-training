"""Native-Minimal G8, policy B v1. No model, teacher, layer, history or scorer inputs."""
from math import sqrt
from typing import NamedTuple
from collections import Counter

VERSION = "B/1"
GROUP = 8


class Plan(NamedTuple):
    action: str
    mask: tuple
    direction: str
    advantage: tuple


def classify(rewards):
    r = tuple(map(str, rewards))
    if len(r) != GROUP or not set(r) <= {"1", "0", "U", "F"}:
        raise ValueError("expected eight Native-Minimal tags")
    off = (False,) * GROUP
    if "F" in r:
        return "SKIP_SCORER_ERROR", off
    c, w = r.count("1"), r.count("0")
    if c == GROUP:
        return "SKIP_ALL_CORRECT", off
    if w == GROUP:
        return "ZERO", (True,) * GROUP
    if c and w:
        return "MIXED", tuple(v != "U" for v in r)
    return "SKIP_UNRESOLVED", off


ROUTERS = {VERSION: classify}
# Zero-group action, direction, mixed-group advantage.
POLICIES = {
    "GRPO-only": ("SKIP_ZERO", "", "sample_std"),
    "M1": ("OPSD", "Reverse", "sample_std"),
    "M1-F": ("OPSD", "Forward", "sample_std"),
    "I-SDPO": ("SDPO", "BiKL", "center"),
}


def decide(rewards, policy, router=VERSION):
    r = tuple(map(str, rewards))
    state, keep = ROUTERS[router](r)
    zero, direction, advantage = POLICIES[policy]
    empty = (None,) * GROUP
    if state == "ZERO":
        return Plan(zero, (False,) * GROUP if zero == "SKIP_ZERO" else keep, direction, empty)
    if state != "MIXED":
        return Plan(state, keep, "", empty)
    n, c = sum(keep), r.count("1")
    mean = c / n
    scale = {"sample_std": sqrt(c * (n-c) / (n * (n-1))) + 1e-6, "center": 1.0}[advantage]
    return Plan("GRPO", keep, "", tuple((int(v)-mean)/scale if m else None
                                       for v, m in zip(r, keep, strict=True)))


def divisors(batch):
    ns = Counter(v[0] // GROUP for v in batch)
    assert all(2 <= v <= GROUP for v in ns.values())
    return {j: len(ns) * ns[j // GROUP] for j, *_ in batch}


def terms(plans):
    active = sum(any(p.mask) for p in plans)
    for i, plan in enumerate(plans):
        for j, keep in enumerate(plan.mask):
            if keep:
                yield i, j, 1 / (active * sum(plan.mask)), plan.advantage[j]
