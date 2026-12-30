"""Static SDPO/GRPO forward and backward. The frozen kernel is shared with build.compose."""

import torch
import numpy as np
from research.isdpo.kernel import target, terms
from ..common import check, digest
from ..grpo import policy, reference_hidden, STANDARD
from ..objectives import hidden, unpack


def flat(params):
    return torch.cat([p.detach().flatten() for p in params])


def fingerprint(vector):
    return digest(vector.detach().cpu().numpy().tobytes())


@torch.no_grad()
def install(params, vector):
    for p, v in zip(params, unpack(vector, params), strict=True):
        p.copy_(v)


@torch.no_grad()
def teacher_hidden(net, params, part, ema):
    selected = [row for row in part if row[-1] == "SDPO"]
    if not selected:
        return {}
    saved = flat(params)
    net.eval()
    try:
        install(params, ema)
        return {j: hidden(net, h, y).detach() for j, _, h, y, _ in selected}
    finally:
        install(params, saved)
        check(torch.equal(flat(params), saved), "student restoration")


def answer(net, recipe, x, h, y, weight, teacher, roll, divisor, diagnose, chunk):
    head = net.get_output_embeddings()
    sd = weight == "SDPO"
    n = len(y)
    check(n and divisor > 0 and (sd or x == h) and chunk > 0, "response mask")
    if sd:
        check(len(roll) == len(teacher) == n, "SDPO lengths")
        net.eval()
        with torch.no_grad():
            old = hidden(net, x, y)
    elif recipe.mixed == STANDARD:
        check(teacher is None and roll is None, "GRPO reference contract")
        frozen = reference_hidden(net, hidden, x, y)
    net.train()
    student = hidden(net, x, y)
    leaf = student.detach().requires_grad_()
    rows = []
    total = 0.0
    hits = 0
    for start in range(0, n, chunk):
        sl = slice(start, start + chunk)
        z = head(leaf[sl])
        act = torch.tensor(y[sl], device=z.device)[:, None]
        if sd:
            with torch.no_grad():
                support = target(head(teacher[sl]))
                lt = head(old[sl]).float().log_softmax(-1).gather(1, act).flatten()
                lr = torch.tensor(roll[sl], dtype=torch.float32, device=z.device)
            pos, trace = terms(
                support, z, lt, lr, diagnose, is_max=2.0, entropy_beta=1.0
            )
            rows.append(trace.cpu().numpy())
        else:
            lp = z.float().log_softmax(-1).gather(1, act).flatten()
            ref = None
            if recipe.mixed == STANDARD:
                with torch.no_grad():
                    ref = (
                        head(frozen[sl])
                        .float()
                        .log_softmax(-1)
                        .gather(1, act)
                        .flatten()
                    )
            pos, ratio, _, _ = policy(recipe.mixed, lp, lp.detach(), ref, weight[1])
            hits += int(((ratio < 0.8) | (ratio > 1.2)).sum().item())
            check(
                lp.requires_grad and ratio.requires_grad and torch.isfinite(lp).all(),
                "policy graph",
            )
        check(pos.requires_grad and torch.isfinite(pos).all(), "position graph")
        loss = pos.sum() / n
        total += loss.item()
        (loss / divisor).backward()
    check(
        student.requires_grad and leaf.grad is not None and len(student) == n,
        "student graph",
    )
    student.backward(leaf.grad)
    return dict(
        loss=total,
        branch="SDPO" if sd else "GRPO",
        length=n,
        eos=y[-1] in (151645, 151643),
        divisor=divisor,
        advantage=None if sd else weight[1],
        ratio_clipped=hits,
        trace=np.concatenate(rows) if sd else None,
    )


def calculate(net, params, recipe, part, grads, denom, ema, lp, diagnose, chunk):
    """One rank. Teacher pass precedes every student pass on that rank."""
    teachers = teacher_hidden(net, params, part, ema)
    stamp = fingerprint(ema)
    records = []
    for j, x, h, y, w in part:
        net.zero_grad(set_to_none=True)
        rec = answer(
            net,
            recipe,
            x,
            h,
            y,
            w,
            teachers.pop(j, None),
            lp.get(j),
            denom[j],
            diagnose,
            chunk,
        )
        check(
            all(p.grad is not None and p.grad.dtype == torch.float32 for p in params),
            "gradient dtype",
        )
        vector = torch.cat([p.grad.flatten() for p in params])
        check(torch.isfinite(vector).all(), "nonfinite gradient")
        grads[j].copy_(vector)
        records.append(
            dict(
                j=j,
                **rec,
                prompt=digest(x),
                context=digest(h),
                tokens=digest(y),
                ema=stamp
            )
        )
    return records
