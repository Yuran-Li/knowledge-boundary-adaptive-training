"""Offline preflight negatives, portable ticket invariance and history replay."""

import sys, os, json, shutil, tempfile, copy, subprocess, types
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "tests")]
from research import records, control, smoke
from src.kbat.common import digest, read, write
from src.kbat.baseline import core
import protocol_audit


def deny(name, fn):
    try:
        fn()
    except (ValueError, RuntimeError, KeyError, AssertionError, FileNotFoundError):
        failed_closed.append(name)
        return
    raise AssertionError(name + " accepted")


assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
failed_closed = []
configs = {k: records.config(core.Q, k, "level1", "lab") for k in records.METHODS}
for k, c in configs.items():
    assert (
        c["scientific_id"]
        == records.config(core.Q, k, "level1", "vast")["scientific_id"]
    )
    assert (
        c["scorer"]
        == "5fc1165d9c6310f9df4d7855892e8d6787976439b851faa5fc82637341dd3a66"
    )
    o = dict(
        action="smoke",
        confirmed=True,
        formal=False,
        resume=False,
        method=k,
        model=core.Q,
        limits=smoke.limits(k),
        platform="vast",
        timeout=600,
        plan_sha=digest(c),
        ids=list("01234567"),
    )
    smoke.validate(o, c)
    deny("budget " + k, lambda: smoke.validate(dict(o, limits={"batches": 3}), c))
    deny("escalation " + k, lambda: smoke.validate(dict(o, formal=True), c))
    deny("resume " + k, lambda: smoke.validate(dict(o, resume=True), c))
    if k in records.ISD_METHODS:
        p = dict(
            method=k,
            name="job",
            model=core.Q,
            suite="level1",
            platform="lab",
            plan_sha=digest(c),
            revision="sim",
            recipe_sha=digest(c["recipe"]),
        )
        m = dict(
            id="job",
            config=c,
            method=k,
            model=core.Q,
            adapter=dict(method=k, revision="sim"),
        )
        control.check_request(m, p)
        deny(
            "other arm " + k,
            lambda: control.check_request(
                m, dict(p, method=next(v for v in records.ISD_METHODS if v != k))
            ),
        )
        deny(
            "wrong config " + k,
            lambda: control.check_request(m, dict(p, recipe_sha="other")),
        )
        deny(
            "wrong revision " + k,
            lambda: control.check_request(m, dict(p, revision="other")),
        )
assert len({c["scientific_id"] for c in configs.values()}) == 5
with tempfile.TemporaryDirectory() as temp:
    t = Path(temp)
    for d in ("configs", "research", "portable", "src"):
        shutil.copytree(
            root / d, t / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
        )
    for name in read(root / "configs/kbat1024/locks.json"):
        if not (t / name).exists():
            (t / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copy(root / name, t / name)
    for name in [
        "src/kbat/baseline/native.py",
        "src/kbat/router_b.py",
        "configs/kbat1024/common.json",
        "configs/research/methods.json",
        "configs/research/isdpo-kbat.json",
        "src/kbat/grpo.py",
        "configs/research/native-b-v1.json",
        "configs/kbat1024/locks.json",
        "research/isdpo/variant.py",
        "configs/kbat1024/qwen3-4b.json",
    ]:
        f = t / name
        raw = f.read_bytes()
        if name.endswith("qwen3-4b.json"):
            doc = read(f)
            doc["train"]["initial"] = "EMA"
            write(f, doc)
        elif name.endswith("common.json"):
            doc = read(f)
            doc["grpo"]["negative_dual_clip"] = 4
            write(f, doc)
        else:
            f.write_bytes(raw + b"\n")
        run = subprocess.run(
            [
                sys.executable,
                "-IB",
                t / "research/control.py",
                "plan",
                "--method",
                "isdpo-kbat",
            ],
            capture_output=True,
            env=dict(os.environ, KBAT_DATA_ROOT=str(core.private())),
        )
        assert (
            run.returncode == 3
            and b"BLOCKED" in run.stderr
            and (name.encode() in run.stderr or b"drift" in run.stderr)
        ), run.stderr
        failed_closed.append(name)
        f.write_bytes(raw)
    from src.kbat import router_b

    original = router_b.__file__
    try:
        router_b.__file__ = str(t / "src/kbat/router_b.py")
        deny("wrong import", records.verify_bindings)
    finally:
        router_b.__file__ = original
    for k in ("KBAT_GRPO_RECIPE", "TRAIN_REWARD", "KBAT_ROUTER", "KBAT_REFERENCE_ID"):
        os.environ[k] = "other"
        try:
            deny(k, records.verify_bindings)
        finally:
            os.environ.pop(k)
    for field in ("grpo", "teacher_type", "router", "reference_kl", "scorer"):
        write(t / "spec", {"method": "isdpo-kbat", field: "other"})
        deny(
            field,
            lambda: control.resolve(
                control.parse(["plan", "--config", str(t / "spec")])
            ),
        )
hist = protocol_audit.collect()
old = read(root / "docs/integration/PROTOCOL_EVIDENCE.json")
for k, v in old["arms"].items():
    assert all(
        hist["arms"][k][field] == v[field] for field in ("config", "plan", "order")
    )
    if hist["arms"][k]["steps"] == v["steps"]:
        assert hist["arms"][k]["chain"] == v["chain"]
    else:
        assert hist["arms"][k]["steps"] > v["steps"]
count = sum(a["questions"] for a in hist["arms"].values())
assert count >= 6176
print(
    json.dumps(
        dict(
            status="CPU_PASS",
            rejected=failed_closed,
            history=hist,
            groups=count,
            additional=count - 6176,
            views=count * 16,
            gpu="GPU_RUNTIME_PENDING",
        )
    )
)
