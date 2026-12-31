"""Explicit managed Zero launch. No evaluation, no implicit device acquisition."""

import argparse
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
import entry
import zero
import legacy
import f4
import tools
import telemetry
import runtime
import torch
from rolling import Rolling
from parallel import Team
from portable import safe, checked, load, require


class Job(zero.Engine):
    def __init__(self, data, team, root, stage="TRAIN"):
        super().__init__(data, team.net, root / stage, team=team)
        self.ident.update(
            stage=stage, protocol=tools.sha(HERE / "protocol.json"), rq3_job=root.name
        )

    def batch(self, previous):
        start = time.monotonic()
        ans = super().batch(previous)
        h = self.state.history[-1]
        rows = self.team.rows
        require(
            len(rows) == 16
            and len({r["key"] for r in rows}) == 16
            and sum(r["N"] for r in rows) == h["valid"],
            "response coverage",
        )
        require(
            sum(len(r["points"]) for r in rows) == h["positive"] + h["negative"]
            and sum(p["n"] for r in rows for p in r["points"]) == h["scored"],
            "probe coverage",
        )
        self.detail = dict(
            rows=rows,
            probe="original_no_kv" if self.probe_engine == "reference" else "kv",
            before=previous,
            after=ans[0],
            seconds=time.monotonic() - start,
            saturated_terms=self.team.saturated,
            grad_scale=min(1.0, 0.1 / (h["clip"] + 1.0e-6)),
            term_cap=self.cfg["term_cap"],
            parallel=self.team.profile,
        )
        telemetry.event("physical_workers", profile=self.team.profile)
        return ans

    def backup(self, m):
        super().backup(m)
        print(
            tools.js(
                dict(
                    arm=self.data.arm,
                    stage=self.ident["stage"],
                    n=m["generation"],
                    head=m["head"],
                    at=time.time(),
                )
            ),
            flush=True,
        )

    def execute(self, resume=False):
        run = f4.bind(legacy.ZeroTrainer.run, Journal=lambda r, i: Rolling(self))
        telemetry.enable(self.root / "telemetry")
        try:
            return run(self, resume=resume)
        finally:
            telemetry.enable(None)


def arguments(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--num-gpus", type=int, choices=range(1, 5), default=1)
    p.add_argument("--probe-engine", choices=["reference", "kv"], default="reference")
    p.add_argument("--arm", choices=sorted(zero.SPEC), required=True)
    for field in ("pin", "job-root", "model", "checkout"):
        p.add_argument("--" + field, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorize", choices=["ZERO_TRAIN_92"], required=True)
    return p.parse_args(argv)


def main(argv):
    entry.offline()
    torch.set_num_threads(1)
    a = arguments(argv)
    root = HERE.parent
    pin = entry.inspect_package(root, a.pin)
    model = safe(a.model)
    cfg = load(HERE / "model.json")
    require(model.name == cfg["revision"], "model revision")
    for k, h in cfg["files"].items():
        checked(model / k, h)
    require(
        {p.name for p in model.iterdir() if p.suffix in (".bin", ".py", ".safetensors")}
        == {k for k in cfg["files"] if k.endswith(".safetensors")},
        "model membership",
    )
    data = zero.Data(zero.Plan(root / "data", probe_engine=a.probe_engine), a.arm)
    dest = safe(a.job_root)
    checkout = safe(a.checkout)
    require(
        not dest.is_relative_to(root) and not dest.is_relative_to(checkout),
        "job location",
    )
    require(
        not torch.cuda.is_initialized() and os.environ.get("KBAT_DEVICE_LOCKS"),
        "managed lock directory",
    )
    sys.path.insert(0, str(checkout))
    from src.kbat.devices import reserve

    with reserve(a.num_gpus) as devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
        net = runtime.setup(model)[0]
        with Team(net, devices, model) as team:
            job = Job(data, team, dest)
            require(job.ident["protocol"] == pin, "protocol")
            outcome = job.execute(a.resume)
            if job.state.updates == 92:
                tools.publish(
                    job.root / "done-92.json",
                    dict(
                        job=dest.name,
                        identity=job.ident,
                        head=outcome["head"],
                        arm=a.arm,
                        step=92,
                        version=job.state.version,
                        result=outcome,
                    ),
                )
            return outcome


if __name__ == "__main__":
    main(sys.argv[1:])
