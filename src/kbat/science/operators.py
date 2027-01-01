"""Five-method operator registry and per-recipe execution, without runtime selection.

Expose the locked implementations by reference. Legacy dynamic builds still
embed the same kernel text. Do not move or regenerate those source files.
"""

import math
import torch
from research.isdpo.kernel import directions, target, terms, ema_update
from ..common import check
from ..grpo import policy, reference_hidden
from ..baseline.loss import bounded_kl, frozen_teacher, update_question
from ..objectives import aggregate
from ..isdpo import gate
from ..isdpo.objective import calculate, teacher_hidden, fingerprint, flat, install
from ..isdpo.reduction import combine

__all__ = (
    "policy",
    "reference_hidden",
    "bounded_kl",
    "frozen_teacher",
    "update_question",
    "directions",
    "target",
    "terms",
    "teacher_hidden",
    "calculate",
    "ema_update",
    "aggregate",
    "combine",
    "flat",
    "install",
    "fingerprint",
    "strategy",
)


class Frozen:
    ema = False

    def calculate(self, ctx, part):
        rows = []
        for j, x, h, y, w in part:
            ctx.net.zero_grad(set_to_none=True)
            div = ctx.route.denominators[j]
            stats = {}
            if isinstance(w, dict):
                from ..online_f2.loss import forward_slot

                check("online_f2" in ctx.cfg and ctx.cfg["cap"] is None, "online loss")
                loss = forward_slot(ctx.net, x, h, y, div, w, stats, ctx.stops)
            else:
                loss = update_question(
                    ctx.net, x, h, y, True, div, w, diagnostics=stats, stops=ctx.stops
                )
            check(
                math.isfinite(loss) and all(p.grad is not None for p in ctx.ps),
                "baseline gradient",
            )
            v = torch.cat([p.grad.detach().view(-1) for p in ctx.ps])
            check(torch.isfinite(v).all(), "nonfinite slot")
            ctx.grads[j].copy_(v)
            rows.append(dict(j=j, loss=loss, divisor=div, **stats))
        return rows

    def reduce(self, ctx, rows):
        norm = 0.0
        if rows:
            aggregate([ctx.grads[r["j"]] for r in rows], ctx.ps)
            norm = float(
                torch.nn.utils.clip_grad_norm_(
                    ctx.ps, ctx.cfg["clip_norm"], error_if_nonfinite=True
                )
            )
        return dict(
            losses=[(r["j"], r["loss"], r["divisor"]) for r in rows], clip=norm
        ), (None, None, 1.0)


class Adaptive:
    ema = True

    def calculate(self, ctx, part):
        return calculate(
            ctx.net,
            ctx.ps,
            ctx.recipe,
            part,
            ctx.grads,
            ctx.route.denominators,
            ctx.state.ema,
            ctx.lp,
            not any(v["D"] for v in ctx.state.history),
            ctx.cfg["logits_chunk"],
        )

    def reduce(self, ctx, rows):
        s = ctx.state
        reduced = combine(ctx.ps, ctx.grads, ctx.route.jobs, rows)
        report = gate.admit(
            ctx.recipe,
            ctx.route,
            ctx.tags,
            ctx.sources,
            rows,
            reduced,
            ctx.ps,
            ctx.opt,
            s.history,
            s.updates,
            s.version,
            fingerprint(s.ema),
            len(ctx.parts),
            schedule_cfg=ctx.cfg,
        )
        return report, reduced


def strategy(recipe):
    recipe.validate_strategy()
    return Adaptive() if recipe.zero == "SDPO" else Frozen()
