"""CPU only. Synthetic fixtures never enter the scientific replay."""

import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.scientific_config import resolve
from src.kbat.baseline import loader
from src.kbat.baseline.loss import bounded_kl, frozen_teacher
from src.kbat.common import digest, read
from src.kbat.objectives import hidden
from src.kbat.online_f2.branch import DYNAMIC, MODES, Branch, Config
from src.kbat.online_f2.judge import Judge, Pending, Store
from src.kbat.online_f2.knowledge import Graph, matched
from src.kbat.online_f2.loss import forward_slot
from src.kbat.orchestration.simulation import ToyStudent
from src.kbat.science.batch import Routing
from src.kbat.unified.epochs import order_for
from src.kbat.unified.evaluation import handoff
from src.kbat.unified.offline import Offline
from src.kbat.unified.trainer import Trainer


def reject(f, *args):
    try:
        f(*args)
    except (Pending, ValueError):
        return
    raise AssertionError("missing rejection")


def node(k, p):
    return dict(
        id=k, parents=p, claim="claim " + k, criterion="test", equivalence="test"
    )


def graph(q):
    return Graph(q, "x", "s", (node("b", ["a"]), node("c", ["b"]), node("a", [])), "v1")


class Fake:
    def __init__(self, w):
        self.wrapper = w

    def encode(self, text):
        return [2, 2]

    def get(self, g, s):
        g.render(s)
        return [2, 10 + len(s)], len(s)


class Callback:
    def __init__(self):
        self.calls = 0
        self.timeout = False

    def __call__(self, uid, q, nodes, y):
        self.calls += 1
        if self.timeout:
            raise TimeoutError()
        return dict(
            request=uid,
            labels={n["id"]: "YES" if n["id"] == "a" else "NO" for n in nodes},
        )


def evaluation_test(root):
    import runpy
    from types import SimpleNamespace as NS
    from unittest.mock import patch

    from src.kbat.unified import launch

    suite = runpy.run_path(str(Path(__file__).with_name("multi_epoch.py")))
    _, parent = resolve("m1-f", platform="vast", epochs=2)
    c = Config("full_solution", 2, 3e-6, 150, hybrid=True)
    b = Branch(c, {}, Fake(parent["recipe"]["wrapper"]))
    args = NS(
        method=c.parent,
        run="fixture",
        suite="level1",
        platform="vast",
        epochs=2,
        through=128,
        placement="weighted",
        hybrid=True,
        telemetry=True,
        host=False,
        pipeline=False,
        wave=16,
        checkpoint=suite["POLICY"],
        online_f2=b,
    )
    plan = launch.plan(args, suite["SOURCE"], args.method)
    recipe, online = b.configure(parent, launch.profile(args))
    assert launch._restore_online(parent, plan["identity"]) == online
    assert (
        plan["identity"]["research_identity"] == recipe.scientific_id
        and plan["config"]["lr"] == c.lr
    )
    # Reuse the original sparse adapter export fixture with the new plan.
    exports = suite["exports"]
    with patch.dict(
        exports.__globals__,
        dict(
            HYBRID=dict(suite["HYBRID"], online_f2=b.spec),
            resolve=lambda *a, **kw: (recipe, online),
        ),
    ):
        exports(root)


def unit(root):
    g = graph("id")
    assert g.order == ("a", "b", "c") and g.static() == {"a"}
    assert g.reveal(dict(a="NO", b="YES", c="YES")) == (set(), {"a"})
    reject(g.render, {"b"})
    reject(g.reveal, dict(a="YES"))
    reject(Graph, "i", "p", "s", (node("a", ["b"]), node("b", ["a"])), "v")
    reject(Graph, "i", "p", "s", (node("a", ["b"]),), "v")
    reject(Graph, "i", "p", "s", (node("a", []), node("a", [])), "v")
    reject(Config, "adaptive_f2", 2, 1e-5, 64)
    s = [{"a"}] * 4 + [{"a", "b"}] * 4
    assert matched(g, s, [1] * 8, Fake("")) == {"a"}
    assert matched(g, s, [1] * 4 + [10] * 4, Fake("")) == {"a", "b"}
    cb = Callback()
    store = Store(root, Judge("fixture", "v", "p", cb))
    kwargs = dict(step=1, epoch=1, slot=0, key="k")

    def ask(y, **kw):
        return store.ask(g, y, **(kwargs | kw))

    cb.timeout = True
    reject(ask, [1])
    cb.timeout = False
    reject(ask, [1])
    assert cb.calls == 1
    a = ask([1], reconcile=True)
    assert a == ask([1]) and cb.calls == 2
    assert a != ask([2]) and a != ask([1], epoch=2, step=65) and cb.calls == 4
    store.judge = Judge("fixture2", "v", "p", cb)
    assert a != ask([1])
    store.judge = Judge("invalid", "v", "p", lambda *x: dict(request=x[0], labels={}))
    reject(ask, [1])
    from types import SimpleNamespace

    from src.kbat.common import write
    from src.kbat.online_f2.judge import Inbox

    inbox = Inbox(root, SimpleNamespace(decode=lambda *args, **kw: "response"))
    store = Store(root, Judge("test", "inbox", "v", inbox))
    b = Branch(Config("adaptive_f2", 1, 1e-5, 64), {"id": g}, Fake(""), store)
    values = ([[1]] * 8, [str(j) for j in range(8)], 1, 1)
    reject(b.select, g, *values)
    requests = list((root / "requests").glob("*.json"))
    assert len(requests) == 8
    for f in requests:
        assert set(read(f)) == {"question", "student", "targets", "instructions"}
        write(
            root / "responses" / f.name,
            dict(
                input=digest(read(f)),
                request=f.stem,
                labels={"a": "NO", "b": "NO", "c": "NO"},
            ),
        )
    assert all(d["visible"] == ["a"] for _, d in b.select(g, *values))
    reject(g.reveal, dict(a="YES", b="NO", c="UNKNOWN"))
    rec, plan = resolve("m1-f")
    tags = list("10UUUUUU" + "0" * 8 + "1" * 112)
    pairs = [([2, 2], [2, 38])] * 16
    ys = [[1, 2]] * 128
    orig = Routing.bind(rec, pairs, ys, tags)
    for norm in ["native_joint", "separate"]:
        b = Branch(Config("full_solution", 1, 1e-5, 64, 0.25, norm), {}, Fake(""))
        route, _ = b.transform(
            dict(step=1, ids=list(range(16))),
            orig,
            list(range(128)),
            ys,
            plan["recipe"],
        )
        assert route.jobs[:2] == orig.jobs[:2] and route.denominators[0] == (
            4 if norm == "native_joint" else 2
        )
        assert route.denominators[8] == (16 if norm == "native_joint" else 8)
        assert route.jobs[2][-1]["online_forward"] == 0.25
    n = ToyStudent()
    z = torch.randn(11, 200, requires_grad=True)
    t = torch.randn(11, 200) * 4
    t.requires_grad_()
    loss = bounded_kl(z, t, True, 128, None)
    tv, ii = t.detach().double().topk(128)
    p = tv.softmax(-1)
    ref = (p * (tv.log_softmax(-1) - z.double().gather(1, ii).log_softmax(-1))).sum(1)
    torch.testing.assert_close(loss.double(), ref, atol=2e-6, rtol=2e-6)
    assert (bounded_kl(z, t, True, 128, 0.06) - loss).abs().max() > 0.1
    loss.sum().backward()
    assert t.grad is None
    torch.testing.assert_close(
        z.grad,
        torch.zeros_like(z).scatter(
            1, ii, z.detach().gather(1, ii).softmax(-1) - p.float()
        ),
        atol=2e-6,
        rtol=2e-6,
    )
    x, h, y = [1, 2], [4, 5, 6], [8, 151645]
    torch.manual_seed(42)
    forward_slot(n, x, h, y, 16, {"online_forward": 0.4}, {}, [151645])
    grad = n.adapter.grad.clone()
    n.zero_grad()
    torch.manual_seed(42)
    teacher = frozen_teacher(n, h, y)
    n.train()
    student = hidden(n, x, y)
    head = n.get_output_embeddings()
    v, ii = head(teacher).topk(128)
    (
        0.4
        / 16
        * (
            v.softmax(-1)
            * (v.log_softmax(-1) - head(student).gather(1, ii).log_softmax(-1))
        )
        .sum(-1)
        .mean()
    ).backward()
    torch.testing.assert_close(grad, n.adapter.grad, rtol=1e-5, atol=1e-9)
    print("graph, fault recovery, isolation, normalizers, Top128 and gradients PASS")


class Run(Offline):
    def read_batch(self, step):
        b, p, r = super().read_batch(step)
        b = self.real_order[step - 1]
        p = [([2, 2], h) for _, h in p]
        for row in r:
            row["prompt_sha"] = digest([2, 2])
        return b, p, r


def train(root):
    _, plan = resolve("m1-f")
    cfg = plan["recipe"]
    first = loader.dataset(cfg)[1]
    bank = {q: graph(q) for b in first for q in b["ids"]}

    def make(mode, path, cb, epochs=1, hybrid=False, lr=5e-6):
        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        c = Config(mode, epochs, lr, 128, hybrid=hybrid)
        svc = Run()
        svc.profile = dict(Offline.profile, epochs=epochs)
        if hybrid:
            svc.profile.update(
                hybrid="resident-kv-v1",
                train=8,
                rollout=8,
                logical=8,
                placement="weighted",
                checkpoint=dict(
                    policy="milestone",
                    every=64,
                    weights_only=True,
                    keep_last=2,
                    lab_keep_last=2,
                ),
            )
        svc.real_order = order_for(first, epochs, cfg["seed"])
        svc.online_f2 = Branch(
            c,
            bank,
            Fake(cfg["wrapper"]),
            Store(
                path.parent / (path.name + "-labels"), Judge("fixture", "v1", "v1", cb)
            )
            if mode in DYNAMIC
            else None,
        )
        return Trainer(c.parent, "test", "a" * 40, path, svc)

    for mode in MODES:
        cb = Callback()
        path = root / mode
        job = make(mode, path, cb)
        res = job.run(through=3)
        assert res["updates"] == 2 and cb.calls == (16 if mode in DYNAMIC else 0)
        assert job.state.history[0]["N"] == (1 if mode == "skip" else 2)
        assert job.state.history[2]["N"] == 0
        assert all(slot.prompt == [2, 2] for slot in job.service.items)
    print("six native CPU branches PASS", flush=True)
    cb = Callback()
    m = "adaptive_f2"
    p = root / "split"

    def run(p, lr=5e-6):
        return make(m, p, cb, 2, True, lr)

    base = run(root / "base")
    result = base.run()
    half = run(p)
    half.run(through=64)
    n = cb.calls
    assert read(p / "recovery.json")["retention"]["states"] == [64]
    a = handoff(
        half.plan,
        half.ident,
        half.state,
        digest(read(p / "step-064/commit.json")),
        "level1",
        epoch_end=True,
    )
    assert a["steps"] == 64 and a["method_id"].startswith("online-f2/")
    reject(lambda: run(p, 6e-6).run(resume=True))
    new = run(p)
    end = new.run(resume=True)
    assert (
        end["version"] == result["version"]
        and end["updates"] == result["updates"] == 96
    )
    assert cb.calls - n == 48 * 8 and cb.calls == 2 * 96 * 8
    assert read(p / "model.json")["steps"] == 128
    assert read(p / "model.json")["weight_id"] != a["weight_id"]
    assert all(torch.equal(u, v) for u, v in zip(new.state.streams, base.state.streams))
    print("hybrid 128 batches, milestones, fault/restart and RNG PASS", flush=True)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    torch.manual_seed(1)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        unit(root / "cache")
        train(root)
        evaluation_test(root / "epoch")
