"""One static research update. No model creation, I/O, device selection or training loop."""

import torch
from research.isdpo.kernel import ema_update
from ..science.batch import Routing
from ..science.recipes import I_METHODS, Recipe
from ..common import check
from ..baseline.state import schedule
from ..orchestration.interfaces import logical_ranks
from .objective import calculate, flat, fingerprint
from .reduction import combine
from .gate import admit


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
    step = cursor.consumed + 1
    check(step <= 64 and 0 <= cursor.updates < step, "cursor")
    check(
        opt.param_groups[0]["lr"] == schedule(cfg, cursor.updates)["lr"],
        "optimizer schedule",
    )
    route = Routing.bind(recipe, pairs, answers, tags)
    if receipt is not None:
        route.verify(receipt)
    sd = {j for j, _, _, _, w in route.jobs if w == "SDPO"}
    check(set(lp) == set(sources) == sd, "SDPO raw LP slots")
    ema = cursor.ema
    stamp = fingerprint(ema)
    diagnostic = not any(g["D"] for g in cursor.history)
    grads = torch.empty((128, ema.numel()), dtype=torch.float32)
    opt.zero_grad(set_to_none=True)

    def rank(index, part):
        return calculate(
            net,
            params,
            recipe,
            part,
            grads,
            route.denominators,
            ema,
            lp,
            diagnostic,
            chunk,
        )

    width = cfg["train_devices"]
    rows = sorted(execute(route.partitions(width), rank), key=lambda r: r["j"])
    net.zero_grad(set_to_none=True)
    reduced = combine(params, grads, route.jobs, rows)
    gate = admit(
        recipe,
        route,
        tags,
        sources,
        rows,
        reduced,
        params,
        opt,
        cursor.history,
        cursor.updates,
        cursor.version,
        stamp,
        width,
    )
    if acknowledge is not None:
        check(acknowledge(step, cursor.version, gate) is True, "rank acknowledgement")
    before = flat(params)
    if route.jobs:
        opt.step()
        ema_update(ema, flat(params), alpha=cfg["ema_new"])
        cursor.updates += 1
        opt.param_groups[0]["lr"] = schedule(cfg, cursor.updates)["lr"]
    current = flat(params)
    delta = torch.linalg.vector_norm(current - before).item()
    check(
        0 <= delta < float("inf") and (delta > 0) == bool(route.jobs), "update failed"
    )
    if route.jobs:
        check(
            all(
                opt.state[p]["step"].item() == cursor.updates
                and opt.state[p]["exp_avg"].dtype
                == opt.state[p]["exp_avg_sq"].dtype
                == p.grad.dtype
                == torch.float32
                for p in params
            ),
            "optimizer state",
        )
    check(
        all(p.grad is None for p in net.parameters() if not p.requires_grad),
        "frozen parameters",
    )
    if cursor.initial is not None:
        gate.update(
            ema_after=fingerprint(ema),
            ema_distance_student=(ema - current).double().norm().item(),
            ema_distance_initial=(ema - cursor.initial).double().norm().item(),
            initial_power=0.95 ** gate["updates"],
        )

    if route.jobs:
        cursor.version = fingerprint(current)
    cursor.history.append(gate)
    return gate, reduced
