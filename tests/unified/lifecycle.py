"""Synthetic CPU continuity, fault injection and acknowledgement barriers."""

import random, os, sys, tempfile, json
from pathlib import Path
import torch, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.kbat.unified.trainer import Trainer
from src.kbat.unified.offline import Offline
from src.kbat.unified.state import Journal
from src.kbat.common import read


def job(root, m, svc=None):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    return Trainer(m, "fixture", "candidate", root, svc or Offline())


def reject(f, *args):
    try:
        f(*args)
    except (ValueError, BlockingIOError):
        return
    raise AssertionError("accepted invalid operation")


def test(root, m):
    a = job(root / "a", m)
    data = a.run(4)
    steps = a.service.events
    assert [k[1] for k in steps if k[0] == "sync"] == [1, 2, 3, 4, 5]
    assert [k[1] for k in steps if k[0] == "export"] == [1, 2, 3, 4]
    assert len(a.service.lookups) == {"isdpo": 10, "isdpo-kbat": 1}.get(m, 0)
    assert data["updates"] == 3 and a.state.cursor == 4
    assert [x[1] for x in steps if x[0] == "missing"] == list(
        range(2 if m.startswith("isdpo") else 1, 5)
    )
    b = job(root / "b", m)
    b.run(3)
    assert b.state.updates == 2
    resumed = job(root / "b", m).run(4, True)
    # Each independently serialized chain must be intact. Compare every
    # scientific field, including RNG and moments, by typed value checksum.
    for path, result in [(root / "a", data), (root / "b", resumed)]:
        with Journal(path, a.ident) as journal:
            journal.load(True)
            assert (
                journal.parent == result["head"] == read(path / "recovery.json")["head"]
            )
            assert journal.export() == read(path / "recovery.json")
    assert resumed == data | {"head": resumed["head"]}
    for n in range(1, 5):
        l, r = [read(root / k / f"step-{n:03}/commit.json") for k in ("a", "b")]
        assert l == r | dict(sha=l["sha"], parent=l["parent"])
    with Journal(root / "b", a.ident) as log:
        pkt = log.load(True)
        reject(job(root / "b", m).run, 4, True)
    for k in (
        "method",
        "source",
        "runtime_identity",
        "source_backend",
        "target_backend",
        "model_identity",
        "dataset_identity",
    ):
        with Journal(root / "b", a.ident | {k: "bad"}) as log:
            reject(log.load, True)
    with (root / "b/step-002/state.pt").open("ab") as f:
        f.write(b"bad")
    reject(job(root / "b", m).run, 4, True)
    return dict(
        cursor=data["cursor"],
        updates=data["updates"],
        version=data["version"],
        state=pkt["version"],
        head=data["head"],
    )


def faults(root):
    class Lost(Offline):
        def sync(self, *a):
            fp, acks = super().sync(*a)
            return fp, acks[:-1] if a[0] == 2 else acks

    class Wrong(Offline):
        def score(self, *a):
            return super().score(*a) | dict(auto="bad")

    class Fail(Offline):
        def backup(self, m):
            raise ValueError("failure after commit")

    for k in (Lost, Wrong, Fail):
        d = root / k.__name__
        reject(job(d, "isdpo", k()).run, 1)
        assert (d / "step-001").exists() == (k == Fail)
        if k == Fail:
            assert job(d, "isdpo").run(2, True)["updates"] == 2


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        out = {
            m: test(Path(d) / m, m)
            for m in ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat")
        }
        faults(Path(d))
        print(json.dumps(out))
