"""Deterministic synthetic inputs shared by two *separate* processes. No production data."""

import contextlib
from types import SimpleNamespace
import hashlib
import torch

CASES = {
    "mixed": "11110000" * 16,
    "zero": "00000000" * 16,
    "joint": ("10UUUUUU" + "00000000" + "11111111" + "001F0000" + "0000000U").ljust(
        128, "U"
    ),
    "skip": ("11111111" + "0U000000" + "10F00000" + "UUUUUUUU") * 4,
    "partial": "011UUU0U" * 16,
    "uneven": ("00000000" + "110000UU" + "1UUUUUUU" + "001F0000") * 4,
}


def inputs(name):
    pairs = [([2, 7 + i], [2, 7 + i, 34, 65]) for i in range(16)]
    ys = [[4, 7, 12, 1][: 1 + j % 4] for j in range(128)]
    return pairs, ys, list(CASES[name])


class Student(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.left = torch.nn.Parameter(torch.linspace(-0.25, 0.25, 129))
        self.right = torch.nn.Parameter(torch.linspace(0.12, -0.2, 128))
        self.register_buffer("base", torch.sin(torch.arange(257.0) / 9))
        self.dropout = torch.nn.Dropout(0.05)
        self.disabled = False
        self.events = []

    def get_base_model(self):
        return self

    def get_output_embeddings(self):
        return torch.nn.Identity()

    @contextlib.contextmanager
    def disable_adapter(self):
        assert not self.training and not self.disabled and not torch.is_grad_enabled()
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def model(self, input_ids, use_cache):
        self.events.append(
            (self.training, torch.is_grad_enabled(), self.disabled, input_ids.size(1))
        )
        h = input_ids.float().unsqueeze(-1) / 40 * self.base
        if not self.disabled:
            h = h + self.dropout(torch.cat([self.left, self.right]))
        return SimpleNamespace(last_hidden_state=h)


def tensor(t):
    if t is None:
        return None
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def witness(net, opt, ema, gate, buf, tr, mean):
    ps = list(net.parameters())
    return dict(
        events=net.events,
        weights=[tensor(p) for p in ps],
        gradients=[tensor(p.grad) for p in ps],
        moments=[[tensor(v) for v in opt.state.get(p, {}).values()] for p in ps],
        ema=tensor(ema),
        branches=tensor(buf),
        trace=tensor(torch.from_numpy(tr)) if tr is not None else None,
        entropy_mean=mean,
        lr=opt.param_groups[0]["lr"],
        rng=tensor(torch.get_rng_state()),
        gate={
            k: v
            for k, v in gate.items()
            if k
            not in (
                "attempt",
                "ts",
                "gate_sha",
                "positions_sha",
                "receipt",
                "sources",
                "prefill_s",
                "rank_ack",
            )
        },
    )
