"""Opt-in host spans and nonblocking device observations. Independent of checkpoint data."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
import os, time, json, re
from ..baseline.monitor import Monitor

_folder = None
_step = None


def enable(folder):
    global _folder
    _folder = folder
    if folder:
        folder.mkdir(parents=True, exist_ok=True)


def step(n):
    global _step
    _step = n


def event(stage, **data):
    if _folder is None:
        return
    pid = os.getpid()
    row = dict(
        stage=stage,
        step=_step,
        pid=pid,
        device=os.environ.get("CUDA_VISIBLE_DEVICES"),
        clock_ns=time.monotonic_ns(),
        **data,
    )
    with (_folder / f"events-{pid}.jsonl").open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


@contextmanager
def span(stage, **info):
    if _folder is None:
        yield
        return
    t = time.monotonic()
    ok = False
    try:
        yield
        ok = True
    finally:
        event(stage, seconds=time.monotonic() - t, ok=ok, **info)


def call(stage, fn, *a, **kw):
    with span(stage):
        return fn(*a, **kw)


class GPU(Monitor):
    def tick(self):
        super().tick()
        for card, h in self.cards.items():
            util = self.nv.nvmlDeviceGetUtilizationRates(h).gpu
            event(
                "gpu",
                card=card,
                util=util,
                peak=self.data[card]["peak"],
                idle_sample=util == 0,
            )


def monitor(ids):
    return GPU("candidate", _folder, ids) if _folder else nullcontext()


@contextmanager
def forwards(ctx, part):
    if not _folder:
        yield
        return
    import torch

    # Events are read only after the existing D2H gradient copies. Never wait.
    events = []
    stack = []
    teachers = sum(w == "SDPO" for *_, w in part)

    def stamp():
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        return e

    def begin(module, args):
        nonlocal teachers
        if module.training:
            kind = "student"
        elif teachers:
            kind = "ema_teacher"
            teachers -= 1
        else:
            kind = "reference_or_actor"
        stack.append((kind, stamp()))

    backward = []

    def start_backward(gradient):
        backward.append(stamp())

    def finish_backward(gradients):
        if backward:
            events.append(("student_backward", backward.pop(), stamp()))

    def end(module, args, out):
        kind, start = stack.pop()
        events.append((kind, start, stamp()))
        if kind == "student" and out.last_hidden_state.requires_grad:
            out.last_hidden_state.register_hook(start_backward)

    model = ctx.net.get_base_model().model
    a = model.register_forward_pre_hook(begin)
    b = model.register_forward_hook(end)
    c = torch.autograd.graph.register_multi_grad_hook(tuple(ctx.ps), finish_backward)
    try:
        yield
    finally:
        c.remove()
        a.remove()
        b.remove()
        timings = {}
        for k, start, stop in events:
            if stop.query():
                timings[k] = timings.get(k, 0) + start.elapsed_time(stop)
        event("forward", ms=timings, pending=sum(not v.query() for _, _, v in events))


def compile_times(lines):
    # Only explicit, unit-bearing durations from logs. Never split engine wall by guesswork.
    out = {"graph": [], "triton": []}
    for line in lines:
        for k, pattern in [("graph", "graph captur"), ("triton", "triton.*compil")]:
            m = re.search(
                pattern + r".*?(?:took|in|time[:=]?)\s*([\d.]+)\s*(ms|seconds?|s)\b",
                line,
                re.I,
            )
            if m:
                out[k].append(float(m[1]) / (1000 if m[2] == "ms" else 1))
    return {k: v or None for k, v in out.items()}
