"""Phase 2 objective with explicit alignment, no padding positions or extra stop tokens."""

import torch
from torch.nn import functional as F


from ..objectives import hidden


from .. import grpo as shared
from pathlib import Path
from ..common import ROOT, read, sha, check


def verify_kernel():
    path = ROOT / "src/kbat/grpo.py"
    check(
        Path(shared.__file__).resolve() == path
        and Path(shared.policy.__code__.co_filename).resolve() == path
        and sha(path) == read(ROOT / "configs/kbat1024/locks.json")["src/kbat/grpo.py"],
        "unexpected GRPO worker source",
    )


verify_kernel()


def policy_loss(lp, old, ref, adv):
    return shared.policy(shared.STANDARD, lp, old, ref, adv)[2:]


def frozen_teacher(model, h, y):
    return shared.reference_hidden(model, hidden, h, y)


def update_question(
    model, x, h, y, distill, denom, weight=1.0, diagnostics=None, stops=None
):
    assert denom > 0 and y and distill and diagnostics is not None and stops
    forward = weight == "forward"
    if forward:
        assert distill and diagnostics is not None
        weight = 1.0
    grpo = isinstance(weight, tuple)
    if grpo:
        assert weight[0] == "GRPO" and x == h and distill
        adv, weight = weight[1], 1.0
        policy_sum = kl_sum = 0.0
    if distill:
        teacher = frozen_teacher(model, h, y)
        assert not teacher.requires_grad
    model.train()
    student = hidden(model, x, y)
    leaf = student.detach().requires_grad_()
    head = model.get_output_embeddings()
    total = 0.0
    stats = []
    import os

    from .core import cfg

    protocol = cfg("common")
    chunk = int(os.getenv("KBAT_CHUNK", "128"))
    for start in range(0, len(y), chunk):
        sl = slice(start, start + chunk)
        z = head(leaf[sl])
        t = None
        if distill:
            with torch.no_grad():
                t = head(teacher[sl])
        if grpo:
            idx = torch.as_tensor(y[sl], device=z.device)[:, None]
            lp = z.float().log_softmax(-1).gather(1, idx).flatten()
            ref = t.float().log_softmax(-1).gather(1, idx).flatten()
            position, _, pg, kl = shared.policy(
                shared.STANDARD,
                lp,
                lp.detach(),
                ref.detach(),
                torch.as_tensor(adv, device=z.device),
            )
            policy_sum += pg.detach().sum().item()
            kl_sum += kl.detach().sum().item()
        else:
            position = bounded_kl(
                z, t, forward, k=protocol["loss_k"], cap=protocol["cap"], stats=stats
            )
        loss = position.sum() / len(y)
        (loss * weight / denom).backward()
        total += loss.detach().item()
    student.backward(leaf.grad)
    if grpo:
        diagnostics.update(
            branch="GRPO",
            advantage=adv,
            policy=policy_sum / len(y),
            kl=kl_sum / len(y),
            length=len(y),
            eos=y[-1] in stops,
            first=y[0],
            last=y[-1],
            old="pre_update_actor_detach",
        )
    elif diagnostics is not None:
        raw, n, pos, mass, *extra = torch.stack(stats).sum(0).tolist()
        if forward:
            rev, positive, negative, removed = extra
            diagnostics.update(
                direction="forward",
                reverse=rev / len(y),
                positive=positive / len(y),
                negative=negative / len(y),
                removed=removed / len(y),
            )
        if not forward:
            diagnostics.update(direction="reverse", removed=raw / len(y) - total)
        diagnostics.update(
            uncapped=raw / len(y),
            capped=total,
            clamped=int(n),
            positions=int(pos),
            fraction=pos / len(y),
            mass=mass / len(y),
            length=len(y),
            eos=y[-1] in stops,
            first=y[0],
            last=y[-1],
        )
    return total


def bounded_kl(student, teacher, forward, k=128, cap=0.06, stats=None):
    """Signed contributions on the frozen teacher support."""
    t, idx = teacher.detach().float().topk(k, dim=-1)
    s = student.gather(-1, idx).float()
    a = F.log_softmax(s, dim=-1)
    b = F.log_softmax(t, dim=-1)
    raw = b.exp() * (b - a) if forward else a.exp() * (a - b)
    clipped = raw if cap is None else raw.clamp_max(cap)
    if stats is not None:
        with torch.no_grad():
            hit = raw > clipped
            mass = (s.logsumexp(-1) - student.float().logsumexp(-1)).exp()
            stats.append(
                torch.stack(
                    (
                        raw.sum(),
                        hit.sum(),
                        hit.any(-1).sum(),
                        mass.sum(),
                    )
                    + (
                        (
                            (a.exp() * (a - b)).sum(),
                            raw.clamp_min(0).sum(),
                            raw.clamp_max(0).sum(),
                            (raw - clipped).sum(),
                        )
                        if forward
                        else ()
                    )
                )
            )
    return clipped.sum(-1)
