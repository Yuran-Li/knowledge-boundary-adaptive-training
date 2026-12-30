"""Deterministic schedules. Only post-score placement can see the answers."""

from ..common import check
from ..grpo import STANDARD
from ..router_b import GROUP

POLICIES = ("original", "length", "effective", "teacher", "weighted")
ROLLOUT_ORDERS = ("original", "length")


def dispatch(missing, ids, strata):
    """Order fresh requests before per-engine continuous batching.

    Frozen *training* strata are available before the first online draw. Even
    unseen questions need no previous decode. For an unknown stratum fall back
    to the original order for the whole batch. Never reassign a slot or seed.
    """
    priority = {"zero": 2, "mixed": 1, "all_correct": 0}
    scores = {}
    for j, slot in missing.items():
        layer = strata.get(ids[j // GROUP])
        if layer not in priority:
            return list(missing)
        scores[j] = (-priority[layer], -int(len(slot.prompt) > 120), j)
    return sorted(missing, key=scores.__getitem__)


def estimates(jobs, answers, recipe):
    costs = {key: [0] * (len(answers) // GROUP) for key in POLICIES[1:]}
    for j, x, h, y, w in jobs:
        i = j // GROUP
        check(answers[j] == y, "slot context")
        if not costs["length"][i]:
            costs["length"][i] = sum(map(len, answers[GROUP * i : GROUP * (i + 1)]))
        costs["effective"][i] += len(y)
        # SDPO has an eval-mode actor pass in addition to EMA. Original Mixed has no reference.
        sd = w == "SDPO"
        ref = not isinstance(w, tuple) or recipe.mixed == STANDARD
        student = len(x) + len(y)
        aux = len(h) + len(y) if ref else 0
        costs["teacher"][i] += student + aux + sd * student

        # Relative-cost model, not calibrated FLOP counts.
        def f(t):
            return t * (8192 + t)

        costs["weighted"][i] += (
            (3 + int(sd)) * f(student)
            + f(aux)
            + 8192 * len(y) * (1 + int(ref) + int(sd))
        )
    return costs


def place(jobs, costs, policy, *, width=4):
    """Assign entire routed groups by LPT, retaining canonical slot order locally."""
    check(policy in POLICIES, "rank policy")
    check(type(width) is int and width > 0, "rank count")
    groups = {r[0] // GROUP for r in jobs}
    if policy == "original":
        ranks = {i: i % width for i in groups}
    else:
        loads = [0] * width
        ranks = {}
        for i in sorted(groups, key=lambda i: (-costs[policy][i], i)):
            rank = min(range(width), key=loads.__getitem__)
            ranks[i] = rank
            loads[rank] += costs[policy][i]
    parts = [[] for _ in range(width)]
    for row in jobs:
        parts[ranks[row[0] // GROUP]].append(row)
    return parts
