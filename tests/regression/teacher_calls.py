"""Regression for the paused mixed + all-wrong teacher-count assumption."""

import os, sys, runpy
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root), str(root / "tests")]
from research import records
from src.kbat.baseline import routing
from src.kbat.baseline.runtime import calculate
from v2_numeric import Tiny

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
pairs, ys, tags = runpy.run_path(str(Path(__file__).with_name("fixtures.py")))[
    "inputs"
]("joint")
for method in ("m1", "m1-f", "grpo"):
    cfg = records.config("qwen3-4b", method, "level1", "lab")["recipe"]
    jobs = routing.jobs(cfg, pairs, ys, tags)
    net = Tiny()
    calls = []
    model = net.model

    def record(input_ids, use_cache):
        if net.disabled:
            calls.append(input_ids.tolist()[0])
        return model(input_ids, use_cache)

    net.model = record
    calculate(
        net, [net.lora], jobs, True, torch.zeros(128, 257), routing.divisors(jobs)
    )
    assert calls == [h + y for _, x, h, y, w in jobs]
    assert sum(isinstance(w, tuple) for *_, w in jobs) == 2
    assert net.refs == len(calls) == (2 if method == "grpo" else 10)
    print(method, net.refs)
