"""Single-pass candidate checks using the existing synthetic service and real order."""

import random
import runpy
from types import SimpleNamespace
import tempfile
from pathlib import Path

import numpy as np
import torch

fixture = SimpleNamespace(
    **runpy.run_path(str(Path(__file__).with_name("online_f2.py")))
)
from src.kbat.common import read
from src.kbat.unified.epochs import schedule
from src.kbat.unified.launch import _restore_online


def run(mode, root):
    _, parent = fixture.resolve("m1-f")
    cfg = parent["recipe"]
    assert cfg["cap"] == 0.06
    order = fixture.loader.dataset(cfg)[1]
    judge = fixture.Callback()
    dynamic = mode == "adaptive_f2"
    bank = {q: fixture.graph(q) for b in order for q in b["ids"]} if dynamic else {}
    config = fixture.Config(mode, 1, 5e-6, 64, 1.0, "preserve_grpo", True)

    def build():
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        svc = fixture.Run()
        svc.profile = dict(
            svc.profile,
            hybrid="resident-kv-v1",
            train=8,
            rollout=8,
            logical=8,
            placement="weighted",
            rollout_order="length",
        )
        svc.real_order = order
        store = (
            fixture.Store(root / "cache", fixture.Judge("fixture", "v1", "v1", judge))
            if dynamic
            else None
        )
        svc.online_f2 = fixture.Branch(
            config, bank, fixture.Fake(cfg["wrapper"]), store
        )
        svc.profile["online_f2"] = svc.online_f2.spec
        return fixture.Trainer("m1-f", "test", "a" * 40, root / mode, svc)

    job = build()
    c = job.cfg
    assert c["cap"] is None and c["clip_norm"] == 0.1 and c["loss_k"] == 128
    assert c["grpo"]["ratio"] == [0.8, 1.2] and c["steps"] == 64
    assert all(schedule(c, k)["lr"] == 5e-6 * (64 - k) / 64 for k in range(65))
    assert _restore_online(parent, job.ident) == job.plan
    job.run(through=2)
    assert judge.calls == 16 * dynamic
    job = build()
    result = job.run(resume=True)
    assert result["updates"] == 48 and judge.calls == 48 * 8 * dynamic
    model = read(root / mode / "model.json")
    assert model["steps"] == 64 and model["method_id"] == c["method_id"]
    assert all(s.prompt == [2, 2] for s in job.service.items)
    assert job.opt.param_groups[0]["lr"] == schedule(c, 48)["lr"]
    print(
        mode,
        "PASS: 64 batches, 48 active updates, weighted Hybrid resume and export",
        flush=True,
    )


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        for arm in ("full_solution", "adaptive_f2"):
            run(arm, Path(folder))
