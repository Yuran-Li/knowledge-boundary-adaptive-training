"""Offline audit or explicit 92-step training. Never schedules evaluation."""

import argparse
import os
import sys
import random
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expert
from expert import ARMS, SPEC, REPO, ZERO, pin, Data
from portable import safe, checked, load
import f4
import legacy
import runtime
import telemetry
import torch
import numpy as np
from rolling import Rolling
from tools import check, js, read, publish
from worker import Team


def consume(batch, callback):
    check(
        len(batch) == 2
        and [r["rank"] for r in batch] == [0, 1]
        and batch[0]["qid"] != batch[1]["qid"],
        "two unique experts",
    )
    for r in batch:
        callback(r)


class Job(legacy.ZeroTrainer):
    def __init__(self, data, team, root, commit):
        check(
            team.ready and data.synthetic == team.synthetic and team.count in (1, 2),
            "replica state",
        )
        if not data.synthetic:
            check(
                type(data) is Data
                and runtime.fingerprint(runtime.adapter(team.net))
                == data.cfg["initial"],
                "initial LoRA",
            )
        self.team = team
        # New arm namespace, same ZeroState backend and 92-step checkpoint validator.
        f4.bind(legacy.ZeroTrainer.__init__, ARMS=ARMS)(
            self, data, team.net, root / "TRAIN"
        )
        self.ident.update(
            method=SPEC["method"],
            stage="TRAIN",
            rq3_job=root.name,
            protocol=pin(),
            source_commit=commit,
            num_gpus=team.count,
            logical_ranks=2,
            targets=data.meta["targets"],
            order=data.meta["order"],
        )

    def batch(self, previous):
        v, tx = f4.bind(legacy.ZeroTrainer.batch, consume=consume)(self, previous)
        rows = self.team.rows
        h = self.state.history[-1]
        check(
            [r["qid"] for r in rows] == self.data.lock["batches"][self.state.cursor - 1]
            and h["valid"] == sum(r["N"] for r in rows),
            "consumption",
        )
        self.detail = dict(
            experts=rows, parallel=self.team.profile, before=previous, after=v
        )
        telemetry.event("expert_update", arm=self.data.arm, **h)
        return v, tx

    def backup(self, m):
        super().backup(m)
        if not self.synthetic:
            print(
                js(
                    dict(
                        arm=self.data.arm,
                        step=m["generation"],
                        head=m["head"],
                        **self.state.history[-1]
                    )
                ),
                flush=True,
            )

    def execute(self, resume=False, through=92):
        telemetry.enable(self.root / "telemetry")
        try:
            run = f4.bind(legacy.ZeroTrainer.run, Journal=lambda root, i: Rolling(self))
            result = run(self, resume=resume, through=through)
            if self.state.updates == 92:
                check(
                    sum(h["valid"] for h in self.state.history)
                    == self.data.meta["tokens"],
                    "epoch token count",
                )
                if not self.synthetic:
                    from src.kbat.handoff import check_adapter

                    dest = self.root / "final"
                    check_adapter(dest, fixed=True)
                    check(result == read(self.root / "terminal.json"), "terminal")
                    model = dict(
                        path=str(dest),
                        sha=result["files"][runtime.WEIGHT],
                        config=result["files"][runtime.CONFIG],
                        version=result["version"],
                    )
                    publish(
                        self.root / "verified.json",
                        dict(
                            model=model,
                            arm=self.data.arm,
                            terminal=result,
                            head=result["head"],
                            commit=read(self.root / "step-092/commit.json"),
                        ),
                    )
            return result
        finally:
            telemetry.enable(None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["inspect", "train"])
    for key in ["data", "model"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--job-root", type=Path)
    p.add_argument("--num-gpus", choices=[1, 2], type=int, default=2)
    p.add_argument("--commit")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--authorize", choices=["SFT_TRAIN_92"])
    a = p.parse_args()
    torch.set_num_threads(1)
    items = expert.examples(a.data.resolve(), a.model)
    print(js(dict(pin=pin(), **items[2])), flush=True)
    if a.command == "inspect":
        return
    check(
        a.authorize
        and a.arm
        and a.job_root
        and a.commit
        and os.environ.get("KBAT_DEVICE_LOCKS"),
        "training requires explicit allocation",
    )
    check(
        a.commit == os.environ.get("KBAT_SFT_COMMIT")
        and re.fullmatch("[a-f0-9]{40}", a.commit)
        and os.environ.get("KBAT_SFT_PIN") == pin(),
        "deployment identity",
    )
    data = Data(items, a.arm)
    root = safe(a.job_root)
    model = safe(a.model)
    check(
        not any(root.is_relative_to(p) for p in [REPO, model, a.data.resolve()]),
        "run location",
    )
    base = load(ZERO / "model.json")
    check(model.name == base["revision"], "revision")
    for name, h in base["files"].items():
        checked(model / name, h)
    check(
        {p.name for p in model.iterdir() if p.suffix in (".bin", ".py", ".safetensors")}
        == {k for k in base["files"] if k.endswith(".safetensors")},
        "base membership",
    )
    from src.kbat.devices import reserve
    from src.kbat.handoff import BASE

    check(BASE == base, "base profile")
    with reserve(a.num_gpus) as devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
        np.random.seed(data.cfg["seed"])
        random.seed(data.cfg["seed"])
        net = runtime.setup(model)[0]
        with Team(net, devices, model) as team:
            job = Job(data, team, root, a.commit)
            print(
                js(dict(identity=job.ident, config=data.cfg, devices=devices)),
                flush=True,
            )
            result = job.execute(resume=a.resume)
            print(js(result), flush=True)


if __name__ == "__main__":
    main()
