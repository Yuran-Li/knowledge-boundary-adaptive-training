"""CPU-only integration test, tiny random layers and real subprocesses."""

import os
import signal
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entry
import torch
import parallel
import train_zero
import zero
import tools
import kv_check
import legacy
import telemetry
from tiny import same, reject
from portable import dump
from rolling import Rolling, selected


class Uneven(kv_check.Fixture):
    def __init__(self, plan, arm):
        super().__init__(plan, arm)
        if self.spec["weight"] == "unit":
            self.probe_engine = "reference"

    def batch(self, n):
        rows = super().batch(n)
        for i, r in enumerate(rows):
            if i % 4:
                r["y"] = r["y"][: i % 4 + 2]
                r["N"] = len(r["y"])
                r["mask"] = [1] * r["N"]
        return rows


def compare(a, b):
    assert a.state.history == b.state.history and a.state.version == b.state.version
    assert same(a.state.streams, b.state.streams)
    assert same(a.opt.state_dict(), b.opt.state_dict())
    assert same([p.grad for p in a.ps], [p.grad for p in b.ps])
    assert same(tools.flat(a.ps), tools.flat(b.ps))


def reset(team, initial):
    team.net.load_state_dict(initial)
    team.install(
        tools.parameters(team.net),
        tools.fingerprint(tools.flat(tools.parameters(team.net))),
    )


def advance(e, n, resume=False):
    with Rolling(e) as log:
        p = log.load(resume, e.verify)
        if p:
            e.state = legacy.ZeroState.restore(p, e.ident, e.net, e.opt, e.cfg, False)
        e.advance(log, e.root / "PAUSE", n, e.state.version)
        assert log.n == n


def checks(root, scratch):
    assert not torch.cuda.is_initialized()
    plans = {m: zero.Plan(root, probe_engine=m) for m in ("reference", "kv")}
    assert [i for i in range(1, 93) if selected(i)] == [16, 32, 48, 64, 80, 92]
    args = [
        "--job-root",
        "run",
        "--arm",
        "F4",
        "--model",
        "model",
        "--checkout",
        "repo",
        "--pin",
        "pin",
        "--authorize",
        "ZERO_TRAIN_92",
    ]
    a = train_zero.arguments(args)
    assert a.num_gpus == 1 and a.probe_engine == "reference"
    for n in (0, 5, False, 1.0):
        reject(lambda: parallel.placement([[]] * 4, n))
    count = 0
    records = []
    for n in (2, 1, 3, 4):
        net = kv_check.network()
        initial = {k: v.detach().clone() for k, v in net.state_dict().items()}
        with parallel.Team(net, range(n), None) as team:
            for arm in zero.SPEC:
                for m, plan in plans.items():
                    args1 = train_zero.arguments(
                        args + ["--num-gpus", str(n), "--probe-engine", m, "--arm", arm]
                    )
                    assert (
                        args1.num_gpus == n
                        and args1.arm == arm
                        and args1.probe_engine == m
                    )
                    data = Uneven(plan, arm)
                    assert zero.Data(plan, arm).probe_engine == data.probe_engine
                    if m == "kv" and arm in ("F0", "F1", "F2"):
                        continue
                    reset(team, initial)
                    a = zero.Engine(data, kv_check.network(), scratch / "serial")
                    b = train_zero.Job(data, team, scratch / f"n{n}-{arm}-{m}")
                    a.batch(a.state.version)
                    advance(b, 1)
                    compare(a, b)
                    assert sorted(
                        j for group in team.assignment for j in group
                    ) == list(range(4))
                    assert len({r["key"] for r in team.rows}) == 16
                    records.append(
                        dict(
                            count=n,
                            arm=arm,
                            mode=m,
                            groups=team.assignment,
                            h=b.state.history[0],
                        )
                    )
                    if arm == "F4" and m == "kv":
                        reject(
                            lambda: advance(
                                train_zero.Job(
                                    Uneven(plans["reference"], arm),
                                    team,
                                    b.root.parents[3],
                                ),
                                2,
                                True,
                            )
                        )
                        reset(team, initial)
                        restored = train_zero.Job(data, team, b.root.parents[3])
                        advance(restored, 3, True)
                        for i in (2, 3):
                            a.batch(a.state.version)
                        compare(a, restored)
                        assert (
                            not (b.root / "step-001/state.pt").exists()
                            and len(list(b.root.glob("step-*/state.pt"))) == 2
                        )
                        assert len(list(b.root.glob("step-*/probes.json"))) == 3
                        reset(team, initial)
                        advance(train_zero.Job(data, team, b.root.parents[3]), 3, True)
                    count += 1
            if n == 2:
                # Only an acknowledged periodic export can leave the rolling set.
                reset(team, initial)
                toy = Uneven(plans["reference"], "F0")
                parent = scratch / "rolling"
                test = train_zero.Job(toy, team, parent)
                advance(test, 18)
                target = test.root / "step-016"
                manifest = tools.read(target / "transfer.json")
                assert (target / "state.pt").is_file()
                from rolling import receipt, verify_packet

                rec = tools.read(target / "commit.json")
                verify_packet(target / "state.pt", rec, toy.cfg)
                tools.publish(
                    target / "ack.json",
                    dict(**receipt(rec), verified=True, manifest=tools.dig(manifest)),
                )
                reset(team, initial)
                advance(train_zero.Job(toy, team, parent), 19, True)
                assert not (target / "state.pt").exists()
                assert len(list(test.root.glob("step-*/state.pt"))) == 2
                reset(team, initial)
                advance(train_zero.Job(toy, team, parent), 19, True)
                proc, pipe = team.workers[0]
                reset(team, initial)
                fault = train_zero.Job(data, team, scratch / "fault")
                os.kill(proc.pid, signal.SIGSTOP)
                try:
                    team.timeout = 0.05
                    try:
                        advance(fault, 1)
                    except TimeoutError:
                        pass
                    else:
                        raise AssertionError("timeout not detected")
                    assert not list(fault.root.glob("step-*"))
                finally:
                    os.kill(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                try:
                    advance(fault, 1)
                except (OSError, EOFError, ValueError):
                    pass
                else:
                    raise AssertionError("lost worker")
                assert not list(fault.root.glob("step-*"))
            if n == 1:
                reset(team, initial)
                reject(
                    lambda: advance(
                        train_zero.Job(
                            Uneven(plans["kv"], "F4"), team, scratch / "n2-F4-kv"
                        ),
                        3,
                        True,
                    )
                )
            children = [p for p, _ in team.workers]
        assert all(p.poll() is not None for p in children)
        print(n, count, flush=True)
    assert not torch.cuda.is_initialized()
    return dict(
        status="PASS",
        cases=records,
        checked=count,
        timeout=True,
        worker_exit=True,
        mode_reject=True,
        topology_reject=True,
    )


if __name__ == "__main__":
    entry.offline()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        dump(Path(sys.argv[2]), checks(Path(sys.argv[1]), Path(tmp)))
