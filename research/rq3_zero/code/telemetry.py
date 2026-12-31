"""Opt-in host spans and nonblocking device observations. Independent of checkpoint data."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
import os, time, json, re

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
