"""Phase 2 objective with explicit alignment, no padding positions or extra stop tokens."""

import torch
from torch.nn import functional as F


def qloss(z, y, t=None):
    assert len(y) > 0 and z.shape[0] == len(y)
    if t is not None:
        assert z.shape == t.shape
        a = F.log_softmax(z.float(), dim=-1)
        b = F.log_softmax(t.detach().float(), dim=-1)
        return (a.exp() * (a - b)).sum(-1)
    return F.cross_entropy(
        z.float(), torch.as_tensor(y, device=z.device), reduction="none"
    )


def aligned(h, p, k):
    assert k > 0 and p > 0 and h.ndim == 2 and len(h) == p + k
    return h[p - 1 : p + k - 1]


def hidden(model, x, y):
    h = (
        model.get_base_model()
        .model(
            input_ids=torch.tensor([x + y], device=next(model.parameters()).device),
            use_cache=False,
        )
        .last_hidden_state
    )
    return aligned(h[0], len(x), len(y))


def update_question(model, x, h, y, distill, denom, weight=1.0):
    assert denom > 0 and y and (distill or h == y)
    model.eval()
    if distill:
        with torch.no_grad(), model.disable_adapter():
            teacher = hidden(model, h, y)
        assert not teacher.requires_grad
    model.train()
    student = hidden(model, x, y)
    leaf = student.detach().requires_grad_()
    head = model.get_output_embeddings()
    total = 0.0
    for start in range(0, len(y), 128):
        sl = slice(start, start + 128)
        z = head(leaf[sl])
        t = None
        if distill:
            with torch.no_grad():
                t = head(teacher[sl])
        loss = qloss(z, y[sl], t).sum() / len(y)
        (loss * weight / denom).backward()
        total += loss.detach().item()
    student.backward(leaf.grad)
    return total


def unpack(flat, params):
    pieces = flat.split([p.numel() for p in params])
    return [v.view_as(p) for v, p in zip(pieces, params, strict=True)]


def aggregate(grads, params):
    total = grads[0].to(params[0].device, copy=True)
    for i in range(1, len(grads)):
        total.add_(grads[i].to(total.device))
    for p, g in zip(params, unpack(total, params), strict=True):
        p.grad = g
