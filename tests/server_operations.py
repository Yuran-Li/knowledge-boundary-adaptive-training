"""Offline lifecycle acceptance. Only private fixtures, never spawn SSH or GPU workers."""

import json, os, runpy, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import bindings, bridge, journal as j, puller
from src.kbat.common import digest


def cli(*args, fail=False):
    result = subprocess.run(
        [ROOT / "kbatctl", *map(str, args)],
        cwd=ROOT,
        env=dict(os.environ, KBAT_PYTHON=sys.executable),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert bool(result.returncode) == fail, (args, result.stderr[-1200:])
    return result.stderr if fail else json.loads(result.stdout)


def rejected(fn, *args):
    try:
        fn(*args)
    except (OSError, ValueError, KeyError):
        return
    raise AssertionError("unsafe operation accepted")


def locks(tmp):
    bindings.check_files(ROOT)
    names = {"configs/kbat1024/locks.json", "configs/research/compatibility.json"}
    for p in (ROOT / "configs/research").glob("*.json"):
        names.add(str(p.relative_to(ROOT)))
        if p.name in ("continuity.lock.json", "grpo-v2.lock.json", "runtime.lock.json"):
            names.update(j.get(p))
        if p.name == "operations.lock.json":
            names.update(j.get(p)["files"])
    for name in names:
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp / name)
    bindings.check_files(tmp)
    for name in (
        "research/monitor.py",
        "research/puller.py",
        "configs/research/continuity.lock.json",
        "configs/research/operations.lock.json",
        "src/kbat/grpo.py",
    ):
        p = tmp / name
        p.write_bytes(p.read_bytes() + b" ")
        rejected(bindings.check_files, tmp)
        shutil.copyfile(ROOT / name, p)


def native(tmp):
    fixture = runpy.run_path(str(ROOT / "tests/continuity_cpu.py"))
    i = fixture["ident"]("grpo")
    job, export = tmp / "job", tmp / "export"
    opts = dict(
        name=i["run"],
        method=i["method"],
        model=i["model"],
        checkout=str(tmp / "tree"),
        continuity=dict(identity=i, identity_sha=digest(i), export=str(export)),
    )
    data, _ = bridge.locations(opts)
    fixture["run"](data, "grpo", 0, 4, export)
    j.put(job / "launch.json", opts)
    root = job / "runs" / i["run"]
    attempt = root / "attempts/unit"
    j.put(root / "current.json", dict(token="unit"))
    j.put(attempt / "request.json", dict(name=i["run"], token="unit"))
    j.put(
        attempt / "status.json",
        dict(status="PAUSED", ended=True, children_clean=True, heartbeat=1),
    )
    (root / "run.lock").touch()
    key = j.pointer(export, "HEAD")
    cmd = [
        "recover",
        "same-instance",
        "--job",
        job,
        "--identity",
        digest(i),
        "--point",
        key,
    ]
    assert "STALE_SUPERVISOR" in cli("monitor", "--job", job)["alerts"]
    assert not (attempt / "PAUSE_REQUEST").exists()
    with j.locked(root / "run.lock"):
        cli(*cmd, fail=True)
    cli(*cmd[:-1], "f" * 64, fail=True)
    assert cli(*cmd)["network"] is False
    restored = cli(*cmd, "--write", "--dest", tmp / "restore")
    assert restored["batches"] == 4 and not restored["run"]
    assert j.sha(tmp / "restore/RESTORED") == restored["receipt"]
    claim = data / "online/step-005/test.claim"
    claim.parent.mkdir(parents=True, exist_ok=True)
    claim.touch()
    cli(*cmd, fail=True)
    claim.unlink()
    state = data / "state-004.pt"
    saved = state.read_bytes()
    state.write_bytes(b"bad")
    cli(*cmd, fail=True)
    state.write_bytes(saved)
    point = j.loadpoint(export, key)
    j.obj(export, point["files"]["train/state-004.pt"][0]).write_bytes(b"damage")
    cli(*cmd, fail=True)


def controls(tmp):
    from src.kbat.unified import launch, replica
    from src.kbat.unified.offline import Offline
    from types import SimpleNamespace as Args

    jobs = runpy.run_path(str(ROOT / "tests/unified/lifecycle.py"))
    live = tmp / "active"

    class Operator(Offline):
        def backup(self, manifest):
            super().backup(manifest)
            if manifest["generation"] == 2:
                launch.pause(live, "fixture", "candidate")

    result = jobs["job"](live, "grpo", Operator()).run(5)
    assert (result["status"], result["cursor"]) == ("PAUSED", 2)
    assert jobs["job"](live, "grpo").run(5, True)["cursor"] == 5
    assert not (live / "PAUSE").exists()
    with patch.object(Path, "read_text", return_value="1 2 3:4 / / rw - nfs4 mock rw"):
        rejected(replica.local_volume, tmp)
    with patch.object(puller, "sftp") as transport:
        target = tmp / "partial"
        puller.receive(
            dict(mode="sftp", source="/readonly"), [("index.json", target)], j.META
        )
        assert transport.call_args.args[1] == [
            "get -af /readonly/index.json " + str(target)
        ]
        rejected(
            puller.receive,
            dict(mode="sftp", source="/readonly"),
            [("../escape", target)],
            j.META,
        )
        assert transport.call_count == 1
    # The device launcher may reconcile a completed prefix without any admission
    # or worker call. Only replace GPU-specific evidence in this control test.
    store = tmp / "prefix"
    args = Args(
        store=store,
        backup=tmp / "mirror",
        scope=None,
        isd_layer=None,
        history=None,
        through=1,
        wave=16,
        telemetry=False,
        host=False,
        pipeline=False,
        placement="original",
        resume=True,
        method="grpo",
    )
    trainer = jobs["job"](store, "grpo")
    trainer.run(1)
    j.put(store / "binding.json", dict(identity=trainer.ident, history="None"))
    j.put(store / "graded-4k-001.json", {})
    with patch.object(
        launch, "plan", return_value=dict(identity=trainer.ident, config=trainer.cfg, stress=False)
    ), patch.object(launch.Device, "verify_evidence") as verify, patch.object(
        launch, "sha", return_value=trainer.state.version
    ), patch.object(
        launch.execution, "prepare", side_effect=AssertionError("repeated admission")
    ), patch.object(
        launch, "reserve", side_effect=AssertionError("device reservation")
    ):
        assert launch.train(args, "candidate")["status"] == "PREFIX_ALREADY_COMMITTED"
        verify.assert_called_once()
        (store / "step-001/state.pt").write_bytes(b"damage")
        rejected(launch.train, args, "candidate")


def lifecycle(tmp):
    store, pub, config = tmp / "store", tmp / "publication", tmp / "config"

    def train(root, n, resume=True):
        return cli(
            "candidate",
            "cpu",
            "--method",
            "isdpo",
            "--run",
            "full",
            "--store",
            root,
            "--through",
            n,
            "--backup",
            pub if root == store else tmp / "other",
            "--instance",
            "unit",
            "--generation",
            "g0",
            *(["--resume"] if resume else []),
        )

    first = train(store, 1, False)
    c = dict(
        mode="local",
        format="unified-v1",
        run="full",
        instance="unit",
        generation="g0",
        source=str(pub),
        vault=str(tmp / "vault"),
        identity=first["publication_identity"],
    )
    j.put(config, c)
    _, d = puller.settings(config)

    def backup(op, fail=False):
        return cli("backup", op, "--config", config, fail=fail)

    assert backup("once")["verified"] == 1
    j.put(config, dict(c, source=str(tmp / "unreachable")))
    backup("once", True)
    j.put(d / "daemon.json", dict(at=1, pid=1, state="RUNNING"))
    for n in (9, 17):
        assert train(store, n)["result"]["cursor"] == n
        args = [
            "monitor",
            "--config",
            config,
            "--store",
            store,
            "--publication",
            pub,
            "--reserve-gib",
            10**6,
        ]
        report = cli(*args)
        assert (
            report["server"]["published"] == n
            and report["server"]["capacity"]["same_device_export"]
        )
        assert (
            report["unverified_batches"] == n - 1 and report["recoverable_through"] == 1
        )
        assert set(report["alerts"]) >= {
            "LAG_OVER_4",
            "OFFLINE_OR_STALE",
            "LOCAL_SPACE_RISK",
            "STALE_DAEMON",
        }
        cli(*args, "--pause", fail=True)
        assert not (store / "PAUSE").exists() and not (d / "control").exists()
    j.put(config, c)
    original = puller.receive
    calls = []

    def interrupt(cfg, pairs, limit):
        if pairs[0][0] == "index.json":
            return original(cfg, pairs, limit)
        calls.append(1)
        if len(calls) == 1:
            key, path = next((k, p) for k, p in pairs if k.endswith("state.pt"))
            path.write_bytes((pub / key).read_bytes()[:33])
            raise ConnectionError("dropped")
        return original(cfg, pairs, limit)

    j.put(d / "control", "unpause")
    clock = [time.time()]

    def tick(seconds):
        clock[0] += seconds
        assert clock[0] - start < 40
        if len(calls) == 1:
            assert j.get(d / "VERIFIED")["batch"] == 1
        if len(calls) > 1:
            j.put(d / "control", "stop")

    start = clock[0]
    with patch.object(puller, "receive", interrupt), patch.object(
        time, "sleep", tick
    ), patch.object(time, "time", lambda: clock[0]):
        puller.service(config, "daemon")
    status = backup("status")
    assert status["verified"] == 17 and status["reused_partial"] == 33
    assert backup("flush")["payload"] == 0
    dest = tmp / "restore"
    assert cli("recover", "restore", "--config", config, "--write", "--dest", dest)[
        "written"
    ]
    new = tmp / "next"
    nextscope = dict(instance="unit", generation="g1")
    j.put(
        new,
        c | nextscope | dict(identity=digest([nextscope, first["result"]["identity"]])),
    )
    seed = cli("backup", "seed", "--config", new, "--from-config", config, "--write")
    assert (
        seed["copied"]
        and not seed["verified"]
        and not j.pointer(puller.settings(new)[1])
    )
    pause = ["candidate", "pause", "--request", "--store", store, "--run"]
    cli(*pause, "wrong", fail=True)
    assert cli(*pause, "full")["status"] == "REQUESTED"
    assert cli("monitor", "--store", store)["server"]["pause_requested"]
    assert train(store, 64)["result"]["cursor"] == 64 and not (store / "PAUSE").exists()
    train(dest, 64)
    for n in range(1, 65):
        k = f"step-{n:03}/commit.json"
        assert j.get(dest / k)["state"] == j.get(store / k)["state"]
    last = backup("flush")
    assert last["verified"] == 64 and last["terminal"] == "ARCHIVE_PENDING"
    assert "ARCHIVE_PENDING" in backup("finalize", True)
    doc = j.get(pub / "index.json")
    doc["phase"] = "archived"
    doc["point"] = digest([doc["scope"], doc["seal"], doc["sizes"], doc["phase"]])
    j.put(pub / "index.json", doc)
    backup("finalize", True)
    assert backup("status")["terminal"] == "ARCHIVE_PENDING"
    (store / "step-064/state.pt").write_bytes(b"corrupt")
    assert "chain" in cli(
        "candidate",
        "cpu",
        "--method",
        "isdpo",
        "--run",
        "full",
        "--store",
        store,
        "--through",
        64,
        "--resume",
        fail=True,
    )
    j.obj(d, doc["files"]["step-064/state.pt"]).write_bytes(b"corrupt")
    cli("recover", "verify", "--config", config, fail=True)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    os.umask(0o077)
    with tempfile.TemporaryDirectory() as temp:
        for test in (locks, controls, native, lifecycle):
            test(Path(temp) / test.__name__)
            print(test.__name__, "PASS", flush=True)
