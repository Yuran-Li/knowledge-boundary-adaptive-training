"""A2 sharding and scaling, with a detached entropy multiplier on SFT only."""

import torch
from torch.nn import functional as F
from common_e2 import a
import objectives
import routing
import trainer5


@torch.no_grad()
def entropy_weight(z):
    log_q = z.detach().float().topk(20, dim=-1).values.log_softmax(-1)
    return -(log_q.exp() * log_q).sum(-1) / 3.0


def terms(z, y):
    # Aligned response positions. Ignore padding in synthetic/padded callers.
    valid = y.ne(-100)
    z, y = z[valid].float(), y[valid]
    w = entropy_weight(z)
    ce = F.cross_entropy(z, y, reduction="none")
    return w * ce, ce.detach(), w


def supervised(model, x, y, scale, chunk=128):
    # A2 hidden already selects [len(x)-1 : len(x)+len(y)-1].
    # Frozen y is unpadded, including the original EOS and trailing newline.
    count = len(y)
    if not count:
        return next(model.parameters()).new_zeros(3), None
    assert -100 not in y
    s = objectives.hidden(model, x, y)
    leaf = s.detach().requires_grad_()
    tokens = torch.tensor(y, device=s.device)
    head = model.get_output_embeddings()
    parts, weights = [], []
    for j in range(0, count, chunk):
        sl = slice(j, j + chunk)
        weighted, ce, w = terms(head(leaf[sl]), tokens[sl])
        loss = weighted.sum() / count
        (scale * loss).backward()
        parts.append(torch.stack([loss.detach(), ce.sum() / count]))
        weights.append(w)
    s.backward(leaf.grad)
    weighted, plain = torch.stack(parts).sum(0)
    w = torch.cat(weights).cpu()
    stats = dict(
        tokens=count,
        mean=float(w.mean()),
        minimum=float(w.min()),
        maximum=float(w.max()),
        bins=torch.histc(w, bins=10, min=0, max=1).long().tolist(),
        ce=float(plain),
        weighted_ce=float(weighted),
    )
    assert sum(stats["bins"]) == count
    return torch.stack(
        [weighted, weighted.new_zeros(()), weighted.new_zeros(())]
    ), stats


def plan(state, batch, rewards, bank, within):
    visits, pool, cursor, picks = routing.plan(
        state, batch, rewards, bank, "A", a.seed(1, within, 0) + 987654
    )
    assert not picks
    return visits, pool, cursor, picks


def shard(model, params, work, cfg, rank, world, diagnose=False):
    # Same global active-question denominator, response partition and SUM as trainer5.
    metrics, norms, stats = {}, {}, {}
    mine = work[rank::world]
    for kind in ("RLVR", "OPSD", "SFT"):
        before = (
            [p.grad.clone() for p in params]
            if diagnose and any(t[0] == kind for t in work)
            else []
        )
        sums = torch.zeros(6, device=params[0].device)
        for k, i, x, h, y, adv, scale in mine:
            if k != kind:
                continue
            if k == "SFT":
                vals, row = supervised(model, x, y, scale)
                if row is not None:
                    stats[i] = row
            else:
                vals = objectives.backward(model, x, h, y, k, adv, scale, cfg)
            sums[:3] += vals
            sums[3] += vals[0] * scale
            sums[4] += len(y)
            sums[5] += 1
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
        metrics[kind] = sums.tolist()
        if before:
            for g, p in zip(before, params, strict=True):
                g.neg_().add_(p.grad)
            trainer5.sum_grads(before)
            norms[kind] = float(
                torch.stack([g.norm() ** 2 for g in before]).sum().sqrt()
            )
            del before
    return metrics, norms, stats
