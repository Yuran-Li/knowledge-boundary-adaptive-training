"""Offline fault injection through the real Journal, replica, ownership and evaluation paths."""

import json, os, runpy, sys, tempfile, time, shutil, errno
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.kbat.unified import replica, state, continuity, evaluation, launch, telemetry
from src.kbat.common import digest, read, write, sha

job = runpy.run_path(str(Path(__file__).with_name("lifecycle.py")))["job"]


def reject(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except (ValueError, KeyError, OSError):
        return
    raise AssertionError("unexpected success")


def mirror(base):
    root, b = base / "main", base / "mirror"

    def send():
        return replica.replicate(root, b, read(root / "recovery.json"))

    job(root, "m1").run(1)
    first = send()
    job(root, "m1").run(2, True)
    f = b / "step-001/state.pt"
    saved = f.read_bytes()
    f.write_bytes(bytes([saved[0] ^ 1]) + saved[1:])
    reject(send)
    assert read(b / "index.json") == first
    f.unlink()
    reject(send)
    f.write_bytes(saved)

    def partial(src, dst, *_):
        dst.write(src.read(12))
        raise OSError(errno.ENOSPC, "injected")

    with patch.object(
        replica.fcntl, "ioctl", side_effect=OSError(errno.EOPNOTSUPP, "test")
    ), patch.object(shutil, "copyfileobj", partial):
        reject(send)
        reject(replica.restore, b, base / "incomplete")
    assert not list(base.rglob(".copy-*")) and not list(base.glob(".restore-*"))
    original = os.replace

    def abort(src, dst):
        if dst == b / "index.json":
            raise InterruptedError()
        return original(src, dst)

    with patch.object(os, "replace", abort):
        reject(send)
    assert read(b / "index.json") == first
    second = send()
    assert second["manifest"]["generation"] == 2
    with patch.object(replica, "copy", side_effect=AssertionError("re-copied history")):
        assert send() == second
    job(root, "m1").run(3, True)
    send()
    (b / "step-002/state.pt").write_bytes(b"bad")
    reject(replica.restore, b, base / "damaged")
    assert replica.retained(b)["latest"] == (1, len(first["files"]), digest(first))
    assert replica.restore(b, base / "retained", point=digest(first))["generation"] == 1
    with patch.object(shutil, "disk_usage", return_value=NS(free=0)):
        reject(continuity.space, root, b, "isdpo", 3, 64, admission=True)
    assert f.read_bytes() == saved


def owner(base):
    a, b = base / "a", base / "b"
    a.mkdir()
    b.mkdir()
    s = dict(instance="a", generation="one")
    new = dict(instance="b", generation="two")
    ident = dict(run_id="job")
    ledger = continuity.Ledger(base / "intent")
    ledger.open(a, s, ident, None, None)
    point = digest("one")
    ledger.signed(
        dict(scope=s, point=point, manifest=dict(head="X", generation=1)), "train"
    )
    write(b / ".restored", dict(point=point, scope=s, head="X"))
    reject(ledger.open, b, new, ident, "X", None)
    reject(ledger.open, b, new, ident, "wrong", point)
    ledger.open(b, new, ident, "X", point)
    reject(ledger.open, a, s, ident, "X", None)
    ledger.begin("train", {"request.claim": digest("x")})
    reject(ledger.open, b, new, ident, "X", None)
    reject(ledger.open, a, s, ident, "X", point)
    reject(continuity.Ledger(base / "missing").open, b, new, ident, "X", point)


def terminal(base):
    root = base / "terminal"
    root.mkdir()
    model = dict(checkpoint="a", source="unit")
    write(root / "handoff.json", dict(model="different", head="a"))
    reject(evaluation.finalize, root, model, "a")
    assert not (root / "model.json").exists()
    (root / "handoff.json").unlink()
    evaluation.finalize(root, model, "a")
    inode = (root / "model.json").stat().st_ino
    for phase in ("trained", "prefix", "evaluated", "lab-marker"):
        evaluation.finalize(root, model, "a")
        assert (root / "model.json").stat().st_ino == inode
        reject(evaluation.finalize, root, model | dict(base_path="other"), "a")
        assert read(root / "model.json") == model
    key = digest("slot")
    content = b'{"token_ids":[151645],"finish_reason":"stop"}'
    pair = {}
    for cap in (4096, 8192):
        row = dict(
            key=key,
            budget=cap,
            output=digest(content),
            ids_sha=digest([151645]),
            score_key="r",
        )
        pair[cap] = dict(row=row, identity="r", checksum=digest(row), rule="r")
    evaluation.save_slot(root, key, content, pair)
    assert evaluation.cached(root, key) == pair
    path = root / "evaluation/cache" / (key + ".json")
    write(path, dict(body={}, sha="bad"))
    reject(evaluation.cached, root, key)


def prefix(base):
    root = base / "final"
    trainer = job(root, "m1")
    trainer.run(64)
    ident = trainer.ident
    args = NS(
        store=root, through=64, backup=base / "term-copy", scope=None, suite="level1"
    )
    p = root / "online/step-065"
    p.mkdir(parents=True)
    (p / launch.WEIGHT).write_bytes(b"mock")
    with state.Journal(root, ident) as log, patch.object(
        launch, "sha", return_value=trainer.state.version
    ), patch.object(launch, "seal", side_effect=lambda m, p: m):
        pkt = log.load(True)
        spec = dict(identity=ident)
        for name in (
            "none",
            "prefix/one.json",
            "evaluation/manifest.json",
            "LAB_VERIFIED",
        ):
            if name != "none":
                write(root / name, dict(marker=name))
            result = launch.resume_prefix(args, spec, log, pkt, None)
            assert result["cursor"] == 64 and result["run"] == False
        assert not (root / "step-065").exists()
        write(root / "model.json", dict(conflict=True))
        reject(launch.resume_prefix, args, spec, log, pkt, None)
        assert read(root / "model.json") == dict(conflict=True)


def positions(base):
    from src.kbat.unified import device
    from src.kbat.unified.offline import Offline
    import numpy as np

    class Recorded(Offline):
        def diagnostics(self, op, reduced):
            self.step = op.state.cursor
            return device.Device.diagnostics(self, op, reduced)

    for m in launch.METHODS:
        svc = Recorded()
        svc.root = base / ("trace-" + m)
        service = job(svc.root, m, svc)
        svc.initial = device.flat(state.parameters(service.net))
        service.run(1)
        doc = read(svc.root / "step-001/commit.json")
        files = doc["evidence"]["diagnostics"]
        assert all(sha(svc.root / n) == h for n, h in files.items())
        if m.startswith("isdpo"):
            trace = np.load(svc.root / "diagnostics-001.npy", allow_pickle=False)
            assert len(trace) and np.isfinite(trace).all()
        else:
            assert set(files) == {"diagnostics-001.json"}


def environment(base):
    args = NS(store=base / "compile", fresh_compile_cache=False)
    args.store.mkdir()
    record = continuity.Ledger(base / "equipment")
    record.state = {}
    with patch.dict(os.environ), patch.object(
        continuity, "hardware", return_value=["x"]
    ):
        continuity.prepare_attempt(args, record, "lab")
        initial = os.environ["VLLM_CACHE_ROOT"]
        Path(initial).mkdir()
        broken = Path(initial) / "broken"
        broken.write_bytes(b"bad")
        continuity.prepare_attempt(args, record, "lab")
        assert os.environ["VLLM_CACHE_ROOT"] == initial
        args.fresh_compile_cache = True
        continuity.prepare_attempt(args, record, "lab")
        assert (
            os.environ["VLLM_CACHE_ROOT"] != initial and broken.read_bytes() == b"bad"
        )
        with patch.object(continuity, "hardware", return_value=["y"]):
            reject(continuity.prepare_attempt, args, record, "lab")
    import subprocess

    probe = """import sys,time,os
sys.path.insert(0,sys.argv[1])
from src.kbat.unified.supervision import supervise
def stall():
    if not os.fork():
        os.setsid()
    time.sleep(30)
sys.exit(supervise(stall,0.5))"""
    run = subprocess.run(
        ["/usr/bin/python3", "-IB", "-c", probe, str(ROOT)],
        capture_output=True,
        timeout=20,
    )
    assert run.returncode == 124 and b"'children_clean': True" in run.stderr, run.stderr


def archive(base):
    from contextlib import nullcontext
    from unittest.mock import Mock
    from src.kbat.baseline import protocol_guard, live, stats

    root = base / "archive"
    k = digest("test")
    content = b'{"token_ids":[151645],"finish_reason":"stop"}'
    attrs = dict(id="question", draw=0, seed=3, bench="unit")
    task = attrs | dict(key=k, scorer="unit", request={"seed": 3})
    pair = {}
    for cap in (4096, 8192):
        row = attrs | dict(
            key=k,
            output=digest(content),
            budget=cap,
            score_key="valid",
            ids_sha=digest([151645]),
        )
        pair[cap] = dict(row=row, checksum=digest(row), identity="valid", rule="unit")
    evaluation.save_slot(root, k, content, pair)
    doc = dict(identity={}, checkpoint="ck", method_id="m", suite="level1", spec={})
    write(root / "model.json", doc)
    write(root / "recovery.json", dict(identity={}, head="ck"))
    args = NS(
        store=root,
        eval_gpus=1,
        through_slots=None,
        telemetry=False,
        scope={},
        backup=base / "sealed",
    )
    ledger = NS(state=dict(pending=None), signed=Mock())
    targets = base / "targets"
    write(targets, {"question": {}})
    empty = NS(
        cache=NS(live={}), existing=Mock(side_effect=AssertionError("lost cache"))
    )
    with patch.object(protocol_guard, "verify"), patch.object(
        launch, "verify", return_value=doc
    ), patch.object(
        launch, "ownership", return_value=nullcontext(ledger)
    ), patch.object(
        launch, "requests", return_value=[task]
    ), patch.object(
        launch.core, "asset", return_value=targets
    ), patch.object(
        live, "Live", return_value=empty
    ), patch.object(
        live, "dispatch", side_effect=AssertionError("reissued")
    ), patch.object(
        stats, "aggregate", return_value=({"unit": 1}, [])
    ), patch.object(
        launch, "replicate", return_value={}
    ) as publish:
        first = launch.run_evaluation(args, "unit")
        with patch.object(
            launch, "dispatch_evaluation", side_effect=AssertionError("already done")
        ):
            assert launch.run_evaluation(args, "unit") == first
            assert publish.call_count == 2 and publish.call_args.kwargs["final"]
            (root / "evaluation/cache" / (k + ".json")).unlink()
            reject(launch.run_evaluation, args, "unit")
            assert publish.call_count == 2
    assert not (root / "LAB_VERIFIED").exists()


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        for fn in (mirror, owner, terminal, prefix, positions, environment, archive):
            t = time.monotonic()
            fn(Path(d))
            print(fn.__name__, "PASS", round(time.monotonic() - t, 4), flush=True)
    assert not torch.cuda.is_initialized()
