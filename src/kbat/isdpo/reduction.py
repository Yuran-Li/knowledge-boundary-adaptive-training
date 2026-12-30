"""Ordered question/answer reduction and frozen gradient diagnostics."""

import math
import torch
import numpy as np
from research.isdpo.kernel import TOL
from ..objectives import unpack
from ..common import check
from .objective import fingerprint


def combine(params, grads, jobs, rows):
    check([r["j"] for r in rows] == [v[0] for v in jobs], "rank order")
    if not jobs:
        return None, None, 1.0
    chunks = [r.pop("trace") for r in rows if r["branch"] == "SDPO"]
    for r in rows:
        r.pop("trace", None)
    trace = np.concatenate(chunks) if chunks else None
    mean = float(trace[:, 5].mean(dtype=np.float64)) if trace is not None else 1.0
    check(math.isfinite(mean) and mean > 0, "global entropy mean")
    branches = torch.zeros(
        (2, grads.shape[1]), device=params[0].device, dtype=torch.float32
    )
    for r in rows:
        sd = r["branch"] == "SDPO"
        branches[0 if sd else 1].add_(grads[r["j"]].to(branches.device))
        if sd:
            r["loss"] /= mean
    branches[0].div_(mean)
    total = branches[0] + branches[1]
    for p, g in zip(params, unpack(total, params), strict=True):
        p.grad = g
    return branches, trace, mean


def measure(branches, params, opt):
    check(
        [id(p) for p in params]
        == [id(p) for group in opt.param_groups for p in group["params"]],
        "optimizer order",
    )
    check(
        len({id(p) for p in params}) == len(params)
        and all(p.requires_grad and p.grad is not None for p in params),
        "parameter layout",
    )
    actual = torch.cat([p.grad.detach().flatten() for p in params])
    sd, rl = branches
    residual = (actual - (sd + rl)).double().norm().item()

    def dot(x, y):
        return torch.dot(x.double(), y.double()).item()

    a2, b2, d, t2 = dot(sd, sd), dot(rl, rl), dot(sd, rl), dot(actual, actual)
    check(
        all(math.isfinite(x) for x in (a2, b2, d, t2, residual)) and residual == 0,
        "vector sum",
    )
    a, b, t = map(math.sqrt, (a2, b2, t2))
    err = t2 - (a2 + b2 + 2 * d)
    check(
        abs(d) <= a * b + 1e-15
        and abs(err) <= TOL["sq_abs"] + TOL["sq_rel"] * (a2 + b2),
        "squared norm",
    )
    good = t2 > max(1e-30, TOL["near"] * (a2 + b2))
    return dict(
        a2=a2,
        b2=b2,
        d=d,
        t2=t2,
        a=a,
        b=b,
        t=t,
        vector_error=residual,
        square_error=err,
        near=not good,
        ratio=a / b if b else None,
        cos=d / (a * b) if a * b else None,
        projD=(a2 + d) / t2 if good else None,
        projR=(b2 + d) / t2 if good else None,
        shareD=a / (a + b) if a + b else None,
        shareR=b / (a + b) if a + b else None,
        grad_sha=fingerprint(actual),
        parameters=len(params),
    )


def clip(params, g):
    check(g["t"] > 0 and g["vector_error"] == 0, "zero active gradient")
    returned = float(
        torch.nn.utils.clip_grad_norm_(params, 0.1, error_if_nonfinite=True)
    )
    after = (
        torch.cat([p.grad.detach().flatten() for p in params]).double().norm().item()
    )
    pred = min(1.0, 0.1 / (g["t"] + 1e-6))
    actual = after / g["t"]
    for v, w in [(returned, g["t"]), (after, pred * g["t"]), (actual, pred)]:
        check(
            math.isclose(v, w, abs_tol=TOL["clip_abs"], rel_tol=TOL["clip_rel"]),
            "global clip",
        )
    g.update(
        clip_norm_return=returned,
        scale=actual,
        predicted=pred,
        post=after,
        clipped=returned + 1e-6 > 0.1,
    )
