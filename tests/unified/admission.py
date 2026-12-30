"""Cold-deployment and real Phase 2 evidence tests. No model weights or generation."""

import os, sys, tempfile, shutil
from pathlib import Path
from types import SimpleNamespace as NS
from dataclasses import replace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from src.kbat.unified import launch, device, history
from src.kbat.common import read, write, digest, sha
from src.kbat.isdpo import inputs
from src.kbat.orchestration.interfaces import Rollout
from src.kbat.science import operators
from src.kbat.science.batch import Routing
from research.scientific_config import resolve
from src.kbat.baseline import scoring_client, core


def reject(fn, *args):
    try:
        fn(*args)
    except (ValueError, OSError, KeyError):
        return
    raise AssertionError("unexpected acceptance")


def plans():
    for platform in ("lab", "vast"):
        for method in launch.METHODS:
            a = NS(
                run="preview",
                suite="level1",
                platform=platform,
                wave=16,
                telemetry=False,
                host=False,
                pipeline=False,
                placement="original",
                through=1,
            )
            spec = launch.plan(a, "unit", method)
            assert spec["identity"]["runtime"]["platform"] == platform
            a.suite = "level2"
            if method.startswith("isdpo"):
                reject(launch.plan, a, "unit", method)
            else:
                assert launch.plan(a, "unit", method)["identity"]["plan"] == digest(
                    resolve(method, suite="level2", platform=platform)[1]
                )
            recipe, _ = resolve(method)
            bad = replace(recipe, zero="unknown")
            reject(operators.strategy, bad)
            reject(Routing.bind, bad, [([], [])] * 16, [[]] * 128, ["1"] * 128)
    print("suite, platform and unknown strategy PASS", flush=True)


def evidence(root, archive, method):
    recipe, plan = resolve(method)
    svc = device.Device(NS(store=root, archive=archive), [], True, {})
    svc.inputs(plan, recipe)
    svc.behavior_version = v = svc.cfg["initial"]
    b, pairs, roster = svc.prepare_batch(1)
    svc.batch = b
    first = archive.lookup(1, history.ARMS[0], v)
    bound = first["bound"]
    items = inputs.slots(svc.cfg, pairs, 1, v)
    assert bound == dict(
        version=v,
        step=1,
        behavior=svc.cfg["behavior"],
        adapter=bound["adapter"],
        roster=digest(roster),
        keys=[s.key for s in items],
    )
    shared = inputs.shared_answers(
        recipe, 1, v, bound, items, svc.reuse, siblings=svc.siblings
    )
    assert len(shared) == 128 and not inputs.shared_answers(
        recipe, 2, "unseen", {}, [], lambda i, a: archive.lookup(i, a, "unseen")
    )
    answers = [shared[i.key]["record"]["token_ids"] for i in items]
    delivery = Rollout(
        bound["adapter"],
        answers,
        {j: dict(sample=shared[x.key]) for j, x in enumerate(items)},
    )
    inputs.validate_rollout(items, delivery, 1, bound["adapter"], shared)
    svc.archive.seed(svc, answers)
    svc.step = 1
    svc.fp = bound["adapter"]
    svc.bound = bound
    svc.pairs = pairs
    svc.path = root / "online/step-001"
    write(root / "bound-001.json", bound)
    os.environ["KBAT_1024_MODEL"] = core.Q
    for suffix in ("", "-4k"):
        old = read(archive.path(history.ARMS[0], "auto" + suffix + "-001.json"))
        for slot in old["slots"]:
            if slot["visible"] in archive.bank:
                assert (
                    read(root / "reward_cache" / (slot["visible"] + ".json"))
                    == archive.bank[slot["visible"]]
                )
    effective = svc.score(1, items, delivery)
    scoring_client.diagnostics(root, dict(arm=core.cfg(core.Q)["arms"]["m1"]), 1)
    for suffix in ("", "-4k"):
        for kind in ("graded", "auto"):
            name = kind + suffix + "-001.json"
            old = read(archive.path(history.ARMS[0], name))
            new = read(root / name)
            if kind == "graded":
                assert all(
                    old[k] == new[k]
                    for k in (
                        "rewards",
                        "strict",
                        "labels",
                        "actions",
                        "selected",
                        "masks",
                        "advantage",
                        "rule",
                    )
                )
            else:
                print(
                    name,
                    "bank",
                    sum(s["visible"] in archive.bank for s in old["slots"]),
                    "cache",
                    new["cache_hits"],
                    "retries",
                    sum(s["attempt"] for s in new["slots"]),
                    flush=True,
                )
                for a, b in zip(old["slots"], new["slots"], strict=True):
                    assert a.keys() == b.keys() and all(
                        a[k] == b[k] for k in a if k != "pid"
                    ), [k for k in a if a[k] != b[k]]
    Routing.bind(recipe, pairs, answers, effective["rewards"]).verify(effective)
    files = svc.diagnostics(
        NS(rows=[], policy=NS(ema=False), sources={}), (None, None, 1.0)
    )
    tx = dict(
        before=v,
        adapter="new",
        binding=digest(bound),
        request=effective["request"],
        receipt=digest(effective),
        reused=sorted(shared),
        lp_files={},
        answers=digest(answers),
        diagnostics=files,
    )

    def stamp(p):
        return (
            ("new" if p.parent.name == "step-002" else bound["adapter"])
            if p.name == device.WEIGHT
            else sha(p)
        )

    with patch.object(device, "sha", stamp):
        svc.verify_evidence(1, tx)
        reject(svc.verify_evidence, 1, tx | dict(reused=[]))
        f = svc.path / (items[0].key + ".json")
        row = read(f)["record"] | dict(seed=-1)
        write(f, dict(record=row, sha=digest(row)))
        reject(svc.verify_evidence, 1, tx)
    print(
        method,
        "128 slots, 256 frozen views, historical bank, effective routing and corruption PASS",
        flush=True,
    )


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    plans()
    a = history.History(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory() as folder:
        for m in launch.METHODS[-2:]:
            evidence(Path(folder) / m, a, m)
            if len(sys.argv) > 2:
                for platform in ("lab", "vast"):
                    (layer,) = (
                        Path(sys.argv[2])
                        / (platform + "-" + m)
                        / "integrated/runs/research"
                    ).glob("*isdpo*")
                    launch.verify_layer(layer, m, platform)
                    reject(
                        launch.verify_layer,
                        layer,
                        m,
                        "lab" if platform == "vast" else "vast",
                    )
                    print(m, platform, "private closure PASS")
    assert not torch.cuda.is_initialized()
