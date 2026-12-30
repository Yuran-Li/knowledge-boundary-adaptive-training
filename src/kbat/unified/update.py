"""One optimizer path. Strategies differ in forward passes, reduction and numerical gates."""

from . import telemetry as tm

import math
import torch
from ..common import check
from .epochs import schedule
from ..science.operators import strategy, ema_update, fingerprint, flat
from .state import parameters


class Update:
    def __init__(
        self,
        recipe,
        plan,
        net,
        opt,
        state,
        route,
        tags,
        lp,
        sources,
        buffer=None,
        *,
        width=None
    ):
        self.recipe, self.cfg = recipe, plan["recipe"]
        self.net, self.opt, self.state = net, opt, state
        self.route, self.tags, self.lp, self.sources = route, tags, lp, sources
        self.parts = route.partitions(
            self.cfg["train_devices"] if width is None else width
        )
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
        step = len(s.history) + 1
        check(0 <= s.updates < step <= self.cfg["steps"], "update cursor")
        check(
            self.opt.param_groups[0]["lr"] == schedule(self.cfg, s.updates)["lr"],
            "schedule",
        )
        self.opt.zero_grad(set_to_none=True)
        rows = sorted(
            execute(self.parts, lambda i, p: self.policy.calculate(self, p)),
            key=lambda r: r["j"],
        )
        check([r["j"] for r in rows] == list(self.route.denominators), "rank coverage")
        self.net.zero_grad(set_to_none=True)
        report, reduced = tm.call("reduce_clip", self.policy.reduce, self, rows)
        check(ack(step, s.version, report) is True, "gradient gate ACK")
        before = flat(self.ps)
        if rows:
            tm.call("optimizer", self.opt.step)
            if self.policy.ema:
                with tm.span("ema"):
                    ema_update(s.ema, flat(self.ps), alpha=self.cfg["ema_new"])
            s.updates += 1
            self.opt.param_groups[0]["lr"] = schedule(self.cfg, s.updates)["lr"]
            check(
                all(
                    self.opt.state[p]["step"].item() == s.updates
                    and self.opt.state[p]["exp_avg"].dtype
                    == self.opt.state[p]["exp_avg_sq"].dtype
                    == p.grad.dtype
                    == torch.float32
                    for p in self.ps
                ),
                "optimizer cursor",
            )
        after = flat(self.ps)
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
            s.version = fingerprint(after)
        # The Phase 4 CPU cursor retains an initial vector for extra diagnostics.
        if getattr(s, "initial", None) is not None:
            report.update(
                ema_after=fingerprint(s.ema),
                ema_distance_student=(s.ema - after).double().norm().item(),
                ema_distance_initial=(s.ema - s.initial).double().norm().item(),
                initial_power=0.95 ** report["updates"],
            )
        s.history.append(
            report
            if self.policy.ema
            else dict(N=len({r["j"] // 8 for r in rows}), **report)
        )
        self.rows = rows
        return report, reduced
