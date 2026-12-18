"""Exclusive G2 stages with atomic progress and bounded transient retries."""

# ruff: noqa: E402, I001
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
import g2
from g2 import HERE
from common_e2 import a, digest, dump, identity, load, output
import protocol_g2 as protocol
import evaluation_g2 as evaluation
import train_g2 as training
from worker_g2 import ready
from tools.record_run import environment


def check_pause(out):
    if (out.parent / "PAUSE").exists():
        raise RuntimeError("PAUSE set")


def wait_turn(out, devices, name):
    while True:
        check_pause(out)
        if ready(devices, name):
            time.sleep(5)
            if ready(devices, name):
                check_pause(out)
                return
        dump(
            out / "status.json",
            dict(status="waiting", stage=name, devices=devices, time=time.time()),
        )
        time.sleep(30)


def audit(out):
    dest = out / "formal/G"
    run = identity()
    assert (dest / "latest.pt").samefile(dest / "round2.pt")
    ck = torch.load(
        dest / "round2.pt", map_location="cpu", weights_only=False, mmap=True
    )
    parent = torch.load(a.SHARED_R1, map_location="cpu", weights_only=False, mmap=True)
    assert all(ck[k] == parent[k] for k in ("order", "manifest", "config"))
    state = parent["state"]
    state["g2"] = run
    bank = load(a.R1_INPUTS / "cache/bank.json")
    routes = collections.Counter()
    clipped = peak = 0
    coefficient = g2.config()[1]["lambda_aux"]
    tokens = responses = 0
    seconds = 0.0
    training.reconcile(dest, 500, run)
    assert len(ck["rng"]) == 4 and set(ck["order"][1]) == set(state["history"])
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
        visits, pool, cursor, _ = g2.plan(state, ids, rewards, bank, j, coefficient)
        aux = [i for i, v in visits.items() if v["aux"]]
        assert (
            visits == m["visits"]
            and m["auxiliary"] == aux
            and m["lambda_aux"] == coefficient
        )
        assert m["active"] == sum(v["action"] != "SKIP" for v in visits.values())
        assert set(m["questions"]) == set(ids)
        for i, row in m["questions"].items():
            assert (row["SFT"] is not None) == (i in aux)
            assert (row["OPSD"] is not None) == (visits[i]["action"] == "OPSD")
            tokens += row["SFT_tokens"]
        training.routing.commit(state, visits, pool, cursor, 2, bool(m["active"]))
        assert m["optimizer_updates"] == state["updates"]
        routes.update("OPSD+SFT" if v["aux"] else v["action"] for v in visits.values())
        peak = max(peak, m["peak_trainer_bytes"])
        clipped += m["clipped"]
        seconds += m["seconds"]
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
        peak_trainer_bytes=peak,
        clipped=clipped,
        clip_rate=clipped / max(1, state["updates"] - 250),
        batch_seconds=seconds,
        adapter=digest(adapter),
        checkpoint=digest(dest / "round2.pt"),
    )
    path = out / "training.json"
    if path.exists():
        assert load(path) == result
    else:
        dump(path, result)


def full(out, devices, lock, mode):
    run = identity()
    if (out / "completion.json").exists():
        done = load(out / "completion.json")
        assert done["identity"] == run and all(
            digest(out / p) == h for p, h in done["sha256"].items()
        )
        dump(out / "status.json", dict(status="complete", time=time.time()))
        print("G2 already complete")
        return
    logs = out / "logs"
    logs.mkdir(exist_ok=True)

    def launch(tag, args, gpus, extra=None):
        start = time.time()
        env = dict(
            os.environ, G2_SESSION=run["protocol"], CUDA_VISIBLE_DEVICES=",".join(gpus)
        )
        env.update(extra or {})
        with (logs / f"{tag}.log").open("a") as f:
            offset = f.tell()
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
        if proc.returncode:
            with (logs / f"{tag}.log").open("rb") as stream:
                stream.seek(max(offset, stream.seek(0, 2) - 65536))
                detail = stream.read().decode(errors="replace")
            if transient(detail):
                raise Transient(tag)
            proc.check_returncode()

    def stage(name):
        protocol.verify()
        wait_turn(out, devices[:4] if name == "smoke" else devices, name)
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
        str(HERE / "train_g2.py"),
    ]
    dest = out / "formal/G"
    if not (out / "smoke.json").exists():
        assert mode in ("full", "train", "smoke")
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
                and receipt["auxiliary"]
            )
            dump(out / "smoke.json", receipt)
    smoke = load(out / "smoke.json")
    assert (
        smoke["identity"] == run
        and smoke["restored"]
        and smoke["parent"] == load(out / "protocol.json")["parent_adapter"]
    )
    if mode == "smoke":
        assert not dest.exists() and not (out / "evaluation").exists()
        dump(out / "status.json", dict(status="smoke passed", time=time.time()))
        return
    check_pause(out)
    if not (out / "training.json").exists():
        assert mode in ("full", "train")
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
    if mode == "train":
        dump(out / "status.json", dict(status="trained", time=time.time()))
        return
    for omni in (False, True):
        tag = "omni" if omni else "numina"
        remaining = evaluation.remaining(out, omni)
        if remaining:
            assert mode in ("full", "eval")
            stage(tag)

            def evaluate(device):
                launch(
                    f"{tag}-{device}", [str(HERE / "evaluation_g2.py"), tag], [device]
                )

            with ThreadPoolExecutor(8) as pool:
                list(pool.map(evaluate, devices[:remaining]))
            assert not evaluation.remaining(out, omni)
    check_pause(out)
    dump(out / "status.json", dict(status="grading and analysis", time=time.time()))
    costs = [load(p) for p in sorted(logs.glob("cost-*.json"))]
    hours = sum(r["gpu_hours"] for r in costs)
    evaluation.report(out, hours)
    dump(out / "status.json", dict(status="complete", time=time.time()))


class Transient(Exception):
    pass


def transient(detail):
    if any(
        s in detail
        for s in (
            "AssertionError",
            "Unresolved training grade",
            "out of memory",
            "ValueError",
            "TimeoutException",
            "FileNotFoundError",
        )
    ):
        return False
    return any(
        s in detail
        for s in (
            "NCCL error",
            "ncclSystemError",
            "ncclRemoteError",
            "Connection reset by peer",
            "Address already in use",
            "generation GPU was acquired",
        )
    )


def main():
    assert __debug__
    mode = sys.argv[1]
    out = output()
    if mode == "check":
        protocol.verify()
        return
    assert mode in ("freeze", "smoke", "train", "full", "eval", "analysis")
    devices = sys.argv[2].split(",") if len(sys.argv) > 2 else []
    count = {"freeze": 0, "analysis": 0, "smoke": 4}.get(mode, 8)
    assert len(devices) == len(set(devices)) == count and set(devices) <= set(
        "01234567"
    )
    with (out.parent / "g2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == "freeze":
            protocol.verify(freeze=True)
            return
        try:
            for attempt in range(3):
                check_pause(out)
                protocol.verify()
                try:
                    full(out, devices, lock.fileno(), mode)
                    return
                except Transient as exc:
                    if attempt == 2:
                        raise
                    dump(
                        out / "status.json",
                        dict(
                            status="retry",
                            attempt=attempt + 1,
                            stage=str(exc),
                            time=time.time(),
                        ),
                    )
                    time.sleep(60 * (attempt + 1))
        except BaseException as exc:
            dump(
                out / "status.json",
                dict(status="stopped", error=repr(exc), time=time.time()),
            )
            raise


if __name__ == "__main__":
    main()
