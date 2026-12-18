"""CPU-only fork verification and immutable input receipt for a single E2 run."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from common_e2 import (
    HERE,
    ROOT,
    PARENT,
    D2,
    a,
    digest,
    dump,
    load,
    local_modules,
    output,
)
import evaluation_e2 as evaluation
import train_e2
import run5  # noqa: F401
from tools import record_run

CONFIG = "1e4e8cd2731daa5da138c23f0ff658cad363af3731e303dcdae465399120303a"
STRATA = "92b703674ac1c338914aee26ac5f786affe3334b15fc9e6b59df5d5ef25a87d9"


def cohort(state, rows):
    path = D2 / "strata_manifest.csv"
    hashes = load(D2 / "strata_verification.json")["sha256"]
    assert digest(path) == STRATA == hashes[path.name]
    with path.open() as f:
        frozen = [r["id"] for r in csv.DictReader(f) if r["stratum"] == "P"]
    path = a.R1_INPUTS / "independent_question_metrics.csv"
    assert digest(path) == hashes[path.name]
    zeros = {"Initial": set(), "R1": set()}
    with path.open() as f:
        for r in csv.DictReader(f):
            if (
                r["checkpoint"] in zeros
                and r["domain"] == "Zero"
                and r["n_graded"] == r["k"] == "8"
                and float(r["correct"]) == 0
            ):
                zeros[r["checkpoint"]].add(r["id"])
    ids = {r["id"] for r in rows if a.region(r) == "Zero"}
    history = {
        i
        for i, (v,) in state["history"].items()
        if v["round"] == 1 and v["action"] == "OPSD" and v["rewards"] == [0] * 8
    }
    assert (
        len(frozen) == len(set(frozen)) == 402
        and set(frozen) == ids & history & zeros["Initial"] & zeros["R1"]
    )
    return frozen


def stamp(path):
    assert path.is_file() and os.access(path, os.R_OK)
    s = path.stat()
    return [
        str(path.resolve()),
        s.st_dev,
        s.st_ino,
        s.st_size,
        s.st_mtime_ns,
        s.st_ctime_ns,
    ]


def resources(out, previous):
    seal = load(a.R1_INPUTS / "freeze.json")
    fork = load(a.R1_INPUTS / "formal/A/fork.json")
    assert (
        fork["sha"]
        == load(a.R1_INPUTS / "completion.json")["shared_fork_sha256"]
        == PARENT
    )
    assert digest(a.OUT / "config.yaml") == CONFIG == seal["config"]
    cfg = load(HERE / "config.yaml")
    assert cfg == dict(a.config(), E2=cfg["E2"])
    assert (
        cfg["E2"]["top"] == 20 and cfg["E2"]["divisor"] == 3 and cfg["E2"]["alpha"] == 1
    )
    phase2 = load(a.P2 / "experiment_config.yaml")
    assert seal["model_weights"] == phase2["model_weights"]
    assert digest(Path(a.MODEL) / "config.json") == phase2["model_config_sha256"]
    assert digest(Path(a.MODEL) / "tokenizer.json") == phase2["tokenizer_sha256"]
    assert (
        digest(Path(a.MODEL) / "tokenizer_config.json")
        == load(Path(os.environ["KBAT_OMNI_GRADER"]))["tokenizer_config_sha256"]
    )
    rows = a.manifest()
    by = {r["id"]: r for r in rows}
    assert (
        len(by) == len(rows) == 2000
        and digest(Path(os.environ["KBAT_DATA"])) == seal["manifest"]
    )
    paths = {
        k: (a.R1_INPUTS / f"cache/{k}.json", seal[k])
        for k in ("bank", "encoded", "order")
    }
    paths["R1"] = (a.SHARED_R1, PARENT)
    paths.update({k: (Path(a.MODEL) / k, v) for k, v in seal["model_weights"].items()})
    verified = {}
    for key, (path, sha) in paths.items():
        item = dict(stat=stamp(path), sha=sha)
        if previous.get("verified", {}).get(key) != item:
            assert digest(path) == sha and stamp(path) == item["stat"], key
        verified[key] = item
    ck = torch.load(a.SHARED_R1, map_location="cpu", mmap=True, weights_only=False)
    assert ck["config"] == CONFIG and ck["manifest"] == seal["manifest"]
    assert ck["order"] == a.schedule(by) == load(a.R1_INPUTS / "cache/order.json")
    assert len(ck["rng"]) == 4 and all(
        set(r) == {"python", "torch", "numpy", "cuda"} for r in ck["rng"]
    )
    state = ck["state"]
    assert state["progress"] == state["updates"] == fork["updates"] == 250
    assert (
        set(state["history"]) == set(by)
        and len(state["pool"]) == 585
        and isinstance(state["cursor"], dict)
    )
    assert ck["optimizer"]["state"] and all(
        int(v["step"]) == 250 for v in ck["optimizer"]["state"].values()
    )
    h = hashlib.sha256()
    for name, v in sorted(ck["adapter"].items()):
        h.update(name.encode())
        h.update(v.contiguous().numpy().tobytes())
    assert h.hexdigest() == fork["adapter"]
    first = ck["order"][1][:8]
    source = a.R1_INPUTS / "formal/A/batches/0251"
    sha = load(source / "metrics.json")["sha"]
    assert sha == digest(
        a.R1_INPUTS / "formal/shared/round1_adapter/adapter_model.safetensors"
    )
    replay = [
        v
        for rank in range(4)
        for v in train_e2.samples(
            source, rank, first, 0, sha, None, None, None, None, True
        )
    ]
    rewards = {i: [] for i in first}
    for slot, _, g in sorted(replay):
        rewards[first[slot // 8]].append(g)
    visits, _, _, _ = train_e2.eaft.plan(state, first, rewards, {}, 0)
    assert any(v["action"] == "SFT" for v in visits.values())
    files = [
        Path(os.environ[k])
        for k in (
            "KBAT_OMNI_GRADER",
            "KBAT_ROSTER",
            "KBAT_REFERENCE_FIXES",
            "KBAT_REFERENCE_REVIEW",
        )
    ]
    files.extend(
        [
            a.ARCHIVE / "phase2_learning_comparison_461/smoke_verified.json",
            *sorted(source.glob("*.json")),
        ]
    )
    files.extend(sorted(Path(a.MODEL).glob("*.json")))
    inputs = {str(p): digest(p) for p in files}
    jobs = evaluation.jobs(out)
    ev = evaluation.ev
    assert [len(ev.data()[d]) for d in ev.DOMAINS] == [500, 1000, 500, 100]
    assert sum(len(rs) * len(ev.seeds(d)) for _, d, rs, _ in jobs) == 10800
    # Bind the exact historical cache inventory without regenerating or regrading it.
    caches = hashlib.sha256()
    for tag in evaluation.CONTROLS:
        for _, domain, _, path in jobs:
            f = evaluation.cache(tag, domain, path)
            for p in (f, f.with_suffix(".grades")):
                caches.update(json.dumps(stamp(p)).encode())
    return dict(
        parent=PARENT,
        parent_adapter=fork["adapter"],
        seal=seal,
        verified=verified,
        input_hashes=inputs,
        controls=caches.hexdigest(),
        config=cfg,
        difference=cfg["E2"],
        P=cohort(state, rows),
        strata_sha=STRATA,
        first=first,
        smoke_sha=sha,
        eval_seeds={d: list(ev.seeds(d)) for d in ev.DOMAINS},
        metrics=evaluation.METRICS,
        graders=dict(Numina="0.8.0", Omni="0.9.0"),
        bootstrap=dict(
            paired="complete questions per contrast",
            seed=42,
            repetitions=10000,
            percentiles=[2.5, 97.5],
        ),
    )


def verify(freeze=False):
    out = output()
    target = out / "protocol.json"
    receipt = load(out.parent / "run.json")
    assert (
        receipt["arm"] == "E2"
        and receipt["run_id"] == out.parent.name
        and not receipt["dirty"]
    )
    assert receipt["parent_sha256"] == PARENT and receipt["config_sha256"] == digest(
        HERE / "config.yaml"
    )
    assert receipt["workspace"] == "workspace" and ROOT == out.parent / "workspace"
    assert receipt["commit"] == record_run.git("rev-parse", "HEAD")
    assert not record_run.git("status", "--porcelain", "--", "*.py", "*.sh", "*.md")
    assert Path(sys.executable).samefile(os.environ["KBAT_PYTHON"])
    assert receipt["environment"] == record_run.environment(True)
    if freeze:
        assert not target.exists() and not (out / "formal").exists()
        out.mkdir(exist_ok=True)
        with (out / "cpu.log").open("w") as log:
            subprocess.run(
                ["bash", "tools/check_cpu.sh", os.environ["E2_PATHS"]],
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    previous = {} if freeze else load(target)
    info = resources(out, previous)
    text = (
        (ROOT / "docs/experiments.md")
        .read_text()
        .split("## Phase 6B · E2")[1]
        .split("\n## ")[0]
    )
    info.update(
        commit=receipt["commit"],
        run_id=receipt["run_id"],
        receipt=digest(out.parent / "run.json"),
        cpu=dict(passed=True, log=digest(out / "cpu.log")),
        modules=local_modules(),
        design=text,
        configs={
            p: digest(ROOT / p)
            for p in record_run.git("ls-files", "*.json", "*.yaml").splitlines()
        },
    )
    info = json.loads(json.dumps(info))
    if freeze:
        dump(target, info)
    else:
        assert info == previous, [k for k in info if info[k] != previous.get(k)]
    print(
        "Verified",
        receipt["run_id"],
        receipt["commit"],
        "R1",
        PARENT,
        "P",
        len(info["P"]),
        "protocol",
        digest(target),
        flush=True,
    )
