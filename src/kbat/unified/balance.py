"""Deterministic question placement. Computing a schedule never touches any RNG."""

from ..common import check
from ..grpo import STANDARD

POLICIES = ("original", "length", "effective", "teacher", "weighted")


def estimates(jobs, answers, recipe):
    costs = {key: [0] * 16 for key in POLICIES[1:]}
    for j, x, h, y, w in jobs:
        i = j // 8
        check(answers[j] == y, "slot context")
        costs["length"][i] = sum(map(len, answers[8 * i : 8 * i + 8]))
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


def place(jobs, costs, policy):
    check(policy in POLICIES, "rank policy")
    if policy == "original":
        return [[r for r in jobs if r[0] // 8 % 4 == i] for i in range(4)]
    loads = [0] * 4
    ranks = {}
    for i in sorted({r[0] // 8 for r in jobs}, key=lambda i: (-costs[policy][i], i)):
        rank = min(range(4), key=lambda k: (loads[k], k))
        ranks[i] = rank
        loads[rank] += costs[policy][i]
    return [[r for r in jobs if ranks[r[0] // 8] == i] for i in range(4)]
