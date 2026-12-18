"""CPU-only fork verification and immutable input receipt for a single G2 run."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

# ruff: noqa: E402, I001
import g2
from g2 import HERE
from common_e2 import ROOT, PARENT, a, digest, dump, load, local_modules, output
from protocol_e2 import CONFIG, STRATA, cohort, stamp
import evaluation_g2 as evaluation
import train_g2 as training
from tools import record_run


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
    _, branch = g2.config()
    assert digest(g2.C / "config.yaml") == CONFIG
    assert load(a.C_INPUTS / "formal/C/fork.json")["adapter"] == fork["adapter"]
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
        for v in training.samples(
            source, rank, first, 0, sha, None, None, None, None, True
        )
    ]
    rewards = {i: [] for i in first}
    for slot, _, g in sorted(replay):
        rewards[first[slot // 8]].append(g)
    visits, _, _, _ = g2.plan(state, first, rewards, {}, 0, branch["lambda_aux"])
    assert any(v["aux"] for v in visits.values())
    files = [
        Path(os.environ[k])
        for k in (
            "KBAT_OMNI_GRADER",
            "KBAT_REFERENCE_FIXES",
            "KBAT_REFERENCE_REVIEW",
        )
    ]
    files.extend(
        [
            a.ARCHIVE / "phase2_learning_comparison_461/smoke_verified.json",
            evaluation.REL,
            evaluation.E2 / "protocol.json",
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
    ids = cohort(state, rows)
    assert ids == load(evaluation.E2 / "protocol.json")["P"]
    return dict(
        relation=evaluation.relation(ids),
        gates=evaluation.GATES,
        validation_sources={
            k: stamp(Path(os.environ[k])) for k in ("KBAT_ROSTER", "KBAT_OMNI")
        },
        parent=PARENT,
        parent_adapter=fork["adapter"],
        seal=seal,
        verified=verified,
        input_hashes=inputs,
        controls=caches.hexdigest(),
        config=cfg,
        difference=branch,
        P=ids,
        strata_sha=STRATA,
        first=first,
        smoke_sha=sha,
        eval_seeds={d: list(ev.seeds(d)) for d in ev.DOMAINS},
        metrics=evaluation.METRICS,
        diagnostics=["parseable", "tokens", "truncated"],
        controls_order=evaluation.CONTROLS,
        relation_contrasts=[["R0", "Rpositive"], ["C", "B1+B2"]],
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
        receipt["arm"] == "G2"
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
    assert Path(g2.__file__).resolve().parent == HERE and HERE.is_relative_to(ROOT)
    assert receipt["environment"] == record_run.environment(True)
    if freeze:
        assert not target.exists() and not (out / "formal").exists()
        out.mkdir(exist_ok=True)
        with (out / "cpu.log").open("w") as log:
            subprocess.run(
                ["bash", "tools/check_cpu.sh", os.environ["G2_PATHS"]],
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
        .split("## Phase 7A · G2")[1]
        .split("\n## ")[0]
    )
    info.update(
        commit=receipt["commit"],
        run_id=receipt["run_id"],
        receipt=digest(out.parent / "run.json"),
        cpu=dict(passed=True, log=digest(out / "cpu.log")),
        modules=local_modules(),
        g2_files={
            str(p.relative_to(ROOT)): digest(p) for p in sorted(HERE.glob("*.py"))
        },
        routing_c=str(Path(g2.routing_c.__file__).resolve().relative_to(ROOT)),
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
