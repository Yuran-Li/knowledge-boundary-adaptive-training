"""One optimizer path. Strategies differ in forward passes, reduction and numerical gates."""

from . import telemetry as tm

import math
import torch
from research.isdpo.kernel import ema_update
from ..common import check
from ..baseline.loss import update_question
from ..baseline.state import schedule
from ..objectives import aggregate
from ..isdpo import objective, reduction, gate
from .state import parameters


class Frozen:
    ema = False

    def calculate(self, ctx, part):
        rows = []
        for j, x, h, y, w in part:
            ctx.net.zero_grad(set_to_none=True)
            div = ctx.route.denominators[j]
            stats = {}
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
        return objective.calculate(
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
        reduced = reduction.combine(ctx.ps, ctx.grads, ctx.route.jobs, rows)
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
            objective.fingerprint(s.ema),
            4,
        )
        return report, reduced


def strategy(recipe):
    return Adaptive() if recipe.zero == "SDPO" else Frozen()


class Update:
    def __init__(
        self, recipe, plan, net, opt, state, route, tags, lp, sources, buffer=None
    ):
        self.recipe, self.cfg = recipe, plan["recipe"]
        self.net, self.opt, self.state = net, opt, state
        self.route, self.tags, self.lp, self.sources = route, tags, lp, sources
        self.ps = parameters(net)
        self.stops = plan["model_config"]["eval"]["engine"]["eos"]
        self.policy = strategy(recipe)
        check(
            __debug__
            and self.ps
            and all(p.is_cuda == (buffer is not None) for p in self.ps),
            "rank storage",
        )
        check(
            self.state.ema is not None if self.policy.ema else self.state.ema is None,
            "teacher state",
        )
        check(
            set(sources)
            == set(lp)
            == {j for j, _, _, _, w in route.jobs if w == "SDPO"},
            "old probability coverage",
        )
        self.grads = (
            buffer[:128]
            if buffer is not None
            else torch.empty(
                (128, sum(p.numel() for p in self.ps)), dtype=torch.float32
            )
        )

    def apply(self, execute, ack):
        s = self.state
        check(
            self.opt.param_groups[0]["lr"] == schedule(self.cfg, s.updates)["lr"],
            "schedule",
        )
        self.opt.zero_grad(set_to_none=True)
        rows = sorted(
            execute(
                self.route.partitions(4), lambda i, p: self.policy.calculate(self, p)
            ),
            key=lambda r: r["j"],
        )
        check([r["j"] for r in rows] == list(self.route.denominators), "rank coverage")
        self.net.zero_grad(set_to_none=True)
        report, reduced = tm.call("reduce_clip", self.policy.reduce, self, rows)
        check(ack(s.cursor + 1, s.version, report) is True, "gradient gate ACK")
        before = objective.flat(self.ps)
        if rows:
            tm.call("optimizer", self.opt.step)
            if self.policy.ema:
                with tm.span("ema"):
                    ema_update(
                        s.ema, objective.flat(self.ps), alpha=self.cfg["ema_new"]
                    )
            s.updates += 1
            self.opt.param_groups[0]["lr"] = schedule(self.cfg, s.updates)["lr"]
            check(
                all(self.opt.state[p]["step"].item() == s.updates for p in self.ps),
                "optimizer cursor",
            )
        after = objective.flat(self.ps)
        delta = float(torch.linalg.vector_norm(after - before))
        check(
            math.isfinite(delta)
            and (delta > 0) == bool(rows)
            and all(
                p.grad is None for p in self.net.parameters() if not p.requires_grad
            ),
            "update",
        )
        if rows:
            s.version = objective.fingerprint(after)
        s.history.append(
            report
            if self.policy.ema
            else dict(N=len({r["j"] // 8 for r in rows}), **report)
        )
        return report, reduced
