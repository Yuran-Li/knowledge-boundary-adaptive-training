"""One response, identical causal offsets and native decomposed backward."""

import os

import torch

from ..baseline.loss import bounded_kl, frozen_teacher
from ..common import check
from ..objectives import hidden


def forward_slot(net, x, h, y, divisor, weight, stats, stops):
    check(set(weight) == {"online_forward"} and divisor > 0 and y, "online objective")
    scale = weight["online_forward"]
    t = frozen_teacher(net, h, y)
    net.train()
    s = hidden(net, x, y)
    leaf = s.detach().requires_grad_()
    head = net.get_output_embeddings()
    chunk = int(os.environ.get("KBAT_CHUNK", 128))
    check(chunk > 0 and not t.requires_grad, "teacher")
    total = 0.0
    for start in range(0, len(y), chunk):
        sl = slice(start, start + chunk)
        with torch.no_grad():
            teacher = head(t[sl])
        loss = bounded_kl(head(leaf[sl]), teacher, True, k=128, cap=None).sum() / len(y)
        (loss * (scale / divisor)).backward()
        total += loss.detach().item()
    s.backward(leaf.grad)
    stats.update(
        direction="forward",
        coefficient=scale,
        uncapped=total,
        clamped=0,
        length=len(y),
        eos=y[-1] in stops,
        first=y[0],
        last=y[-1],
    )
    return total * scale
