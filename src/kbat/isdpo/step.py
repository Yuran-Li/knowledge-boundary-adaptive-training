"""Compatibility for Phase 4 fixtures supplying precomputed trajectories and LPs."""

from ..science.batch import Routing
from ..science.recipes import I_METHODS, Recipe
from ..common import check
from ..orchestration.interfaces import logical_ranks
from ..unified.update import Update


def update(
    plan,
    net,
    opt,
    cursor,
    pairs,
    answers,
    tags,
    lp,
    sources,
    *,
    receipt=None,
    execute=logical_ranks,
    acknowledge=None,
    chunk=128
):
    recipe = Recipe.resolve(plan)
    check(__debug__ and recipe.method in I_METHODS, "static I-SDPO only")
    cfg = plan["recipe"]
    params = [p for p in net.parameters() if p.requires_grad]
    check(params and all(p.device.type == "cpu" for p in params), "CPU candidate only")
    route = Routing.bind(recipe, pairs, answers, tags)
    if receipt is not None:
        route.verify(receipt)
    # The chunk override belongs only to the static differential fixture.
    plan = plan | dict(recipe=cfg | dict(logits_chunk=chunk))
    op = Update(recipe, plan, net, opt, cursor, route, tags, lp, sources)
    return op.apply(
        execute, acknowledge if acknowledge is not None else lambda *_: True
    )
