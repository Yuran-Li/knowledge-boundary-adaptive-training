"""CPU regression for hybrid topology, phase barriers, training and archive."""

import os
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from research.unified_archive import checkpoint
from src.kbat.common import read
from src.kbat.unified import launch, residency, workers
from src.kbat.unified.offline import Offline
from src.kbat.unified.state import Journal, State, logical_width
from src.kbat.orchestration.state import checksum

b = NS(**runpy.run_path(str(here / "balancing.py")))
reject = b.fixture.reject


def phases():
    operations = []

    def rpc(fn, args):
        assert fn is residency.kv_pages
        operations.append(args[0])
        return [dict(graphs=engine.graphs)]

    engine = NS(
        collective_rpc=rpc,
        graphs=12,
        has_unfinished_requests=lambda: False,
        reset_prefix_cache=lambda: operations.append("reset"),
    )
    cache = residency.Cache(engine)
    reject(cache.switch, "wake")
    with patch.object(engine, "has_unfinished_requests", return_value=True):
        reject(cache.switch, "sleep")
    cache.switch("sleep")
    reject(cache.switch, "sleep")
    cache.switch("wake")
    assert operations == ["inspect", "reset", "sleep", "wake"]
    engine.graphs += 1
    reject(cache.switch, "sleep")
    assert not cache.awake

    channels = []
    replies = []
    for i in range(8):
        child = object.__new__(workers.Child)
        child.proc = NS(pid=i)
        child.pipe = NS(send=replies.append)
        child.receive = lambda i=i: ("sleep", 2, "actor", i, None)
        channels.append(child)
    reject(residency.transition, channels[:-1], "sleep", 2, "actor")
    residency.transition(channels, "sleep", 2, "actor")
    assert replies == [("sleep", 2, "actor", None, None)] * 8
    reject(residency.transition, channels, "sleep", 3, "actor")
    engine.graphs = 12
    pipe = NS(
        send=lambda r: None, recv=iter([("sleep", 0, None, None, None), None]).__next__
    )
    with patch.object(
        residency, "create", return_value=(NS(llm_engine=engine), None, None)
    ):
        workers.rollout_rank(pipe, "unit", None, True)
        assert operations[-3:] == ["reset", "sleep", "wake"]
        pipe.recv = iter(
            [("sleep", 0, None, None, None), ("sync", 1, "x", None, None)]
        ).__next__
        reject(workers.rollout_rank, pipe, "unit", None, True)
        assert operations[-3:] == ["reset", "sleep", "wake"]


def recovery(root):
    args = NS(
        wave=16,
        telemetry=False,
        host=False,
        pipeline=False,
        hybrid=True,
        placement="original",
        rollout_order="length",
    )
    reject(launch.profile, args)
    args.placement = "weighted"
    profile = launch.profile(args)
    assert logical_width(profile) == 8
    reject(logical_width, dict(profile, train=4))

    def job(path):
        svc = Offline()
        svc.profile = dict(profile, adapter=Offline.profile["adapter"])
        return b.fixture.job(root / path, "isdpo-kbat", svc)

    a = job("direct")
    assert a.run(3)["updates"] == 2
    job("split").run(1)
    reject(b.fixture.job(root / "split", "isdpo-kbat").run, 2, True)
    c = job("split")
    assert c.run(3, True)["updates"] == 2
    with Journal(root / "direct", a.ident) as lhs, Journal(
        root / "split", c.ident
    ) as rhs:
        pkt = rhs.load(True)
        assert checksum(lhs.load(True)) == checksum(pkt)
        assert len(pkt["rng"]["logical"]) == 8
        State.validate(pkt, c.cfg, True)
        folder = root / "split/step-003"
        checkpoint(folder / "state.pt", read(folder / "commit.json"))
        pkt["rng"]["logical"].pop()
        reject(State.validate, pkt, c.cfg, True)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    phases()
    b.assignment()
    for method in launch.METHODS:
        assert b.update(method, "weighted", fixed_masks=True, width=8) == b.update(
            method, "weighted", fixed_masks=True
        )
        print(
            method, "fixed-mask 4/8 gradient, global clip, optimizer and EMA agreement"
        )
    with tempfile.TemporaryDirectory() as tmp:
        b.generation(Path(tmp), width=8)
        recovery(Path(tmp))
    assert not torch.cuda.is_initialized()
    print("8-rank dispatch, phase fences, cleanup, RNG, archive and resume PASS")
