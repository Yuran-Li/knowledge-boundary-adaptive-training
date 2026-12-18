"""Foreground only. A2 idle-device polling after an explicit reservation and D2 completion."""

import collections
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import fcntl
import os
import subprocess
import sys
import tempfile
import time

import torch
from common_e2 import D2, HERE, a, digest, dump, identity, load, output
import protocol_e2 as protocol
import evaluation_e2 as evaluation
import train_e2 as training
import run5
from tools.record_run import environment


def d2_done(root):
    if (root / "recovery/PAUSE").exists():
        raise RuntimeError("D2 paused")
    # Prefer the recovery receipt for the current shared-scheduling driver.
    recovery = root / "logs/recovery-shared.json"
    if not recovery.exists():
        recovery = root / "logs/recovery.json"
    if recovery.exists():
        state = load(recovery)
        if (
            state["last"]["event"] in ("blocked", "stopped", "failed")
            or state.get("launching")
            or state.get("next_try")
        ):
            raise RuntimeError("Inspect D2 recovery before E2")
    if not (root / "completion.json").exists():
        return False
    result = load(root / "completion.json")
    audit = load(root / "tests/training.json")
    assert audit["passed"] is True and audit["adapter"] == result["checkpoint"]
    assert isinstance(result["engineering_pass"], bool)
    for name in (
        "REPORT.md",
        "results.csv",
        "paired_questions.csv",
        "unknown_grades.csv",
    ):
        assert digest(root / name) == result["sha256"][name]
    return True


def wait_turn(out, devices):
    assert len(devices) == 8 and set(devices) == set("01234567")
    while True:
        ready = d2_done(D2)
        if ready and set(devices) <= set(run5.available()):
            time.sleep(5)
            if d2_done(D2) and set(devices) <= set(run5.available()):
                return
        status = (
            "waiting for 8 idle reserved GPUs" if ready else "waiting for D2 completion"
        )
        dump(out / "status.json", dict(status=status, time=time.time()))
        print(time.ctime(), status, flush=True)
        time.sleep(30)


def audit(out):
    dest = out / "formal/E"
    run = identity()
    assert (dest / "latest.pt").samefile(dest / "round2.pt")
    ck = torch.load(
        dest / "round2.pt", map_location="cpu", weights_only=False, mmap=True
    )
    parent = torch.load(a.SHARED_R1, map_location="cpu", weights_only=False, mmap=True)
    assert all(ck[k] == parent[k] for k in ("order", "manifest", "config"))
    state = parent["state"]
    state["e2"] = run
    bank = load(a.R1_INPUTS / "cache/bank.json")
    routes = collections.Counter()
    bins = [0] * 10
    tokens = responses = 0
    weight = 0.0
    training.reconcile(dest, 500, run)
    for j in range(250):
        ids = ck["order"][1][j * 8 : j * 8 + 8]
        folder = dest / "batches" / f"{251 + j:04d}"
        m = load(folder / "metrics.json")
        assert list(m["visits"]) == ids and len(m["files"]) == 8
        rewards = {i: [] for i in ids}
        samples = [
            item
            for rank in range(4)
            for item in training.samples(
                folder, rank, ids, j, m["sha"], None, None, None, None, True
            )
        ]
        for slot, _, score in sorted(samples):
            rewards[ids[slot // 8]].append(score)
            responses += 1
        visits, pool, cursor, _ = training.eaft.plan(state, ids, rewards, bank, j)
        assert visits == m["visits"] and set(m["eaft"]) == {
            i for i, v in visits.items() if v["action"] == "SFT"
        }
        active = any(v["action"] != "SKIP" for v in visits.values())
        training.routing.commit(state, visits, pool, cursor, 2, active)
        assert m["optimizer_updates"] == state["updates"]
        routes.update(
            "EAFT" if v["action"] == "SFT" else v["action"] for v in visits.values()
        )
        for s in m["eaft"].values():
            assert sum(s["bins"]) == s["tokens"]
            bins = [x + y for x, y in zip(bins, s["bins"], strict=True)]
            tokens += s["tokens"]
            weight += s["mean"] * s["tokens"]
    assert state == ck["state"] and responses == 16000 and sum(routes.values()) == 2000
    assert all(
        int(v["step"]) == state["updates"] for v in ck["optimizer"]["state"].values()
    )
    adapter = dest / "round2_adapter/adapter_model.safetensors"
    from safetensors.torch import load_file

    saved = load_file(str(adapter))
    assert saved.keys() == ck["adapter"].keys() and all(
        torch.equal(v, saved[k]) for k, v in ck["adapter"].items()
    )
    result = dict(
        identity=run,
        passed=True,
        batches=250,
        progress=500,
        updates=state["updates"],
        r2_updates=state["updates"] - 250,
        responses=responses,
        routes=dict(routes),
        tokens=tokens,
        bins=bins,
        token_mean=weight / tokens if tokens else None,
        adapter=digest(adapter),
        checkpoint=digest(dest / "round2.pt"),
    )
    path = out / "training.json"
    if path.exists():
        assert load(path) == result
    else:
        dump(path, result)


def full(out, devices, lock):
    run = identity()
    if (out / "completion.json").exists():
        done = load(out / "completion.json")
        assert done["identity"] == run and all(
            digest(out / p) == h for p, h in done["sha256"].items()
        )
        print("E2 already complete")
        return
    logs = out / "logs"
    logs.mkdir(exist_ok=True)

    def launch(tag, args, gpus, extra=None):
        start = time.time()
        env = dict(
            os.environ, E2_SESSION=run["protocol"], CUDA_VISIBLE_DEVICES=",".join(gpus)
        )
        env.update(extra or {})
        with (logs / f"{tag}.log").open("a") as f:
            proc = subprocess.run(
                [sys.executable, "-Bu", *args],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT,
                pass_fds=(lock,),
            )
        elapsed = time.time() - start
        allocated = gpus + (extra["GEN_GPUS"].split(",") if extra else [])
        dump(
            logs / f"cost-{tag}-{time.time_ns()}.json",
            dict(
                tag=tag,
                start=start,
                devices=allocated,
                seconds=elapsed,
                gpu_hours=elapsed * len(allocated) / 3600,
                returncode=proc.returncode,
            ),
        )
        proc.check_returncode()

    def stage(name):
        wait_turn(out, devices)
        protocol.verify()
        wait_turn(out, devices)
        dump(out / "status.json", dict(status=name, time=time.time(), devices=devices))
        dump(
            logs / f"environment-{name}-{time.time_ns()}.json",
            dict(stage=name, devices=devices, environment=environment(False)),
        )

    cmd = [
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        str(HERE / "train_e2.py"),
    ]
    dest = out / "formal/E"
    if not (out / "smoke.json").exists():
        assert not dest.exists() and not (out / "evaluation").exists()
        stage("smoke")
        with tempfile.TemporaryDirectory(dir=out, prefix="smoke-") as folder:
            launch("smoke", [*cmd, "smoke", folder], devices[:4])
            receipt = load(Path(folder) / "passed.json")
            assert (
                receipt["identity"] == run
                and receipt["ranks"] == list(range(4))
                and receipt["restored"]
            )
            assert (
                receipt["first"] == load(out / "protocol.json")["first"]
                and receipt["eaft"]
            )
            dump(out / "smoke.json", receipt)
    smoke = load(out / "smoke.json")
    assert (
        smoke["identity"] == run
        and smoke["restored"]
        and smoke["parent"] == load(out / "protocol.json")["parent_adapter"]
    )
    if not (out / "training.json").exists():
        if dest.exists() and not (dest / "latest.pt").exists():
            training.reconcile(dest, 250, run)
            if (dest / "fork.json").exists():
                assert load(dest / "fork.json")["identity"] == run
            else:
                assert not any(dest.iterdir())
        assert not (out / "evaluation").exists()
        stage("formal")
        launch(
            "formal",
            [*cmd, "formal", str(dest)],
            devices[:4],
            dict(GEN_GPUS=",".join(devices[4:])),
        )
    audit(out)
    for omni in (False, True):
        tag = "omni" if omni else "numina"
        remaining = evaluation.remaining(out, omni)
        if remaining:
            stage(tag)

            def evaluate(device):
                launch(
                    f"{tag}-{device}", [str(HERE / "evaluation_e2.py"), tag], [device]
                )

            with ThreadPoolExecutor(8) as pool:
                list(pool.map(evaluate, devices[:remaining]))
            assert not evaluation.remaining(out, omni)
    dump(out / "status.json", dict(status="grading and analysis", time=time.time()))
    costs = [load(p) for p in sorted(logs.glob("cost-*.json"))]
    hours = sum(r["gpu_hours"] for r in costs)
    evaluation.report(out, hours)
    dump(out / "status.json", dict(status="complete", time=time.time()))


def main():
    assert __debug__
    mode = sys.argv[1]
    out = output()
    if mode == "check":
        protocol.verify()
        return
    assert mode in ("freeze", "full")
    with (out.parent / "e2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol.verify(freeze=mode == "freeze")
        if mode == "full":
            try:
                full(out, sys.argv[2].split(","), lock.fileno())
            except BaseException as exc:
                dump(
                    out / "status.json",
                    dict(status="stopped", error=str(exc), time=time.time()),
                )
                raise


if __name__ == "__main__":
    main()
