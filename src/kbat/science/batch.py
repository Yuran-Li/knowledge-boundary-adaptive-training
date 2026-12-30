"""One validated Native-Minimal receipt and its Router B/1 supervision sites."""

from dataclasses import dataclass
from ..common import check
from ..router_b import divisors, terms


@dataclass(frozen=True)
class Routing:
    plans: tuple
    jobs: list
    denominators: dict

    @classmethod
    def bind(cls, recipe, pairs, answers, tags):
        recipe.validate_strategy()
        check(len(pairs) == 16 and len(answers) == len(tags) == 128, "G8 slots")
        plans = tuple(recipe.route(tags[i : i + 8]) for i in range(0, 128, 8))
        jobs = []
        for i, j, _, adv in terms(plans):
            index = 8 * i + j
            x, h = pairs[i]
            if adv is not None:
                h = x
                weight = ("GRPO", adv)
            else:
                check(plans[i].action == recipe.zero, "zero branch")
                weight = (
                    "SDPO"
                    if recipe.zero == "SDPO"
                    else ("forward" if recipe.direction == "Forward" else 1.0)
                )
            jobs.append((index, x, h, answers[index], weight))
        return cls(plans, jobs, divisors(jobs))

    def receipt(self):
        return dict(
            actions=[p.action for p in self.plans],
            masks=[list(p.mask) for p in self.plans],
            advantage=[list(p.advantage) for p in self.plans],
            selected=list(self.denominators),
        )

    def verify(self, receipt):
        for field, value in self.receipt().items():
            check(receipt[field] == value, "scoring receipt: " + field)

    def partitions(self, width):
        # Preserve question-local slots, including empty ranks.
        check(width in (1, 2, 4, 8), "logical rank count")
        return [
            [job for job in self.jobs if job[0] // 8 % width == i] for i in range(width)
        ]
