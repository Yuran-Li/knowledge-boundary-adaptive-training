"""V2 smoke tickets. Reuse the frozen capacity gates, never the legacy trainer checkout."""

from pathlib import Path
import os, sys, subprocess, json, secrets, socket, time

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from research import records, source
from src.kbat.common import check, read, digest, write
from src.kbat.baseline.core import Q

BATCHES = {"grpo": 1, "m1": 1, "m1-f": 2, "isdpo-kbat": 2, "isdpo": 2}


def limits(method):
    n = BATCHES[method]
    return dict(updates=n, batches=n, generations=128 * n + 1)


def validate(o, c):
    check(
        o["action"] == "smoke"
        and o["confirmed"]
        and not o["formal"]
        and not o["resume"]
        and o["method"] == c["method"]
        and o["model"] == c["model"] == Q
        and o["limits"]
        == (
            dict(updates=1, batches=1, generations=129)
            if o.get("split") == "first"
            else limits(o["method"])
        )
        and o["platform"] == "vast"
        and 0 < o["timeout"] <= 3600
        and o["plan_sha"] == digest(c)
        and c["recipe"]["steps"] == 64
        and o["ids"] == list("01234567"),
        "invalid v2 smoke ticket",
    )

    if o.get("split"):
        from research import split

        t = o["continuity"]
        i = t["identity"]
        check(
            o["method"] == split.ARM
            and o["split"] in ("first", "second")
            and bool(t.get("restore")) == (o["split"] == "second")
            and dict(i, generation="s1", fork=None)
            == split.identity(
                c, dict(commit=o["commit"], content=o["source"]), o["smoke_id"]
            )
            and i["generation"] == ("s2" if o["split"] == "second" else "s1"),
            "split identity",
        )
        if o["split"] == "second":
            m = read(Path(t["restore"]) / "RESTORED")
            check(
                m["point"] == i["fork"]
                and m["manifest"]["batch"] == 1
                and m["manifest"]["identity"] == dict(i, generation="s1", fork=None),
                "split parent",
            )
        else:
            check(i["fork"] is None, "fresh split required")


def bounded(attempt, o):
    # Called by the independently snapshotted supervisor only after target gates.
    sys.path.insert(0, str(BASE / "portable"))
    from derive import derive

    d = BASE / "src/kbat/baseline"
    check(
        o["action"] == "smoke" and not o["formal"] and Path(o["checkout"]) == BASE,
        "bounded only",
    )
    with (d / "stage0c_smoke.py").open("x") as f:
        f.write(derive(d / "runtime.py"))
    (BASE / "runs").mkdir(exist_ok=True)
    write(BASE / "runs/smoke-limits.json", o["limits"], True)
    for stage in ("bounded", "reload", "eval"):
        started=time.monotonic()
        write(attempt/(stage+".start.json"),dict(time=time.time()),True)
        check(not (attempt / "STOP").exists(), "stopped")
        subprocess.run(
            [sys.executable, "-IB", BASE / "portable/job.py", attempt, stage],
            cwd=BASE,
            check=True,
        )
        write(attempt/(stage+".end.json"),dict(time=time.time(),seconds=time.monotonic()-started),True)
    result = read(attempt / "metrics.json")
    check(
        result["commit"] == o["commit"]
        and result["total_generations"] <= o["limits"]["generations"]
        and result["status"] == "GPU_SMOKE_PASS",
        "missing v2 smoke proof",
    )
    return 0


def child(root, out, method, timeout, execute, parent_commit, kit):
    os.environ["KBAT_DATA_ROOT"] = str(root / "stage0c/private")
    src = source.inspect()
    check(
        src["commit"] == parent_commit and 0 < timeout <= 3600,
        "moved checkout or timeout",
    )
    cfg = records.config(Q, method, "level1", "vast")
    name = "s1-" + method
    job = out / "runs" / name
    code = job / "source"
    isd = method in records.ISD_METHODS
    req = dict(
        action="smoke",
        method=method,
        operation="train",
        integrated=True,
        confirmed=execute,
        model=Q,
        platform="vast",
        suite="level1",
        name=name,
        family=name,
        formal=False,
        resume=False,
        limits=limits(method),
        timeout=timeout,
        grace=20,
        root=str(root),
        output=str(out),
        assets=os.environ["KBAT_DATA_ROOT"],
        source=src["content"],
        commit=src["commit"],
        gate_kit=str(kit),
        checkout=str(job / "isdpo" if isd else code),
        python=sys.executable,
        token=secrets.token_hex(16),
        ids=list("01234567"),
        port=29537,
        plan_sha=digest(cfg),
        scientific_id=cfg["scientific_id"],
        mixed=cfg["components"]["mixed"],
    )
    if not execute:
        print(json.dumps(dict(status="DRY_RUN", run=False, request=req)))
        return 0
    stage = read(out / "status.json")
    if stage.get("split") and isd:
        from research import split

        part = stage["split"]
        i = split.identity(cfg, src, stage["smoke_id"])
        if part == "first":
            req["limits"] = dict(updates=1, batches=1, generations=129)
            ticket = dict(identity=i)
        else:
            ticket = dict(
                identity=dict(i, generation="s2", fork=stage["point"]),
                restore=stage["restore"],
                receipt=stage["receipt"],
            )
        req.update(split=part, smoke_id=stage["smoke_id"], continuity=ticket)
    validate(req, cfg)
    check(
        socket.gethostname().split(".")[0].lower() != "brandon"
        and Path(sys.prefix) == root / "runtime/env",
        "target only",
    )
    stage = read(out / "status.json")
    check(
        stage["pid"] == os.getppid()
        and stage["current"] == method
        and stage["status"] == "RUNNING"
        and read(root / ".stage1-started")["output"]
        == stage.get("original_output", str(out))
        and read(out / "plan.json")["commit"] == src["commit"]
        and method in read(out / "plan.json")["methods"]
        and not (out / "STOP").exists(),
        "not the active one-shot controller",
    )
    if stage.get("split"):
        from research import split
        from research import journal as j

        budget = j.get(split.HOME / "budget")
        check(
            stage["smoke_id"] == budget["id"]
            and budget["commit"] == parent_commit
            and str(root) == budget["root"]
            and str(out)
            == (budget["out"] + (".return" if stage["split"] == "second" else "")),
            "wrong deployment or smoke id",
        )
        offset = {
            "grpo": 0,
            "m1": 1,
            "m1-f": 2,
            "isdpo-kbat": 5 if stage["split"] == "second" else 4,
        }[method]
        split.debit(split.HOME, budget, method, offset, 2 if method == "m1-f" else 1)
    source.check_tools(root)
    check(source.snapshot(code) == src, "snapshot changed")
    if isd:
        info = json.loads(
            subprocess.check_output(
                [
                    "/usr/bin/python3",
                    "-IB",
                    code / "research/isdpo/build.py",
                    root,
                    job / "build",
                    "vast",
                    method,
                ]
            )
        )
        req.update(
            revision=info["revision"],
            delta=info["sha256"],
            recipe_sha=digest(cfg["recipe"]),
        )
    req["timeout"] = min(
        timeout,
        int(stage["start_monotonic"] + stage["max_seconds"] - time.monotonic() - 45),
    )
    validate(req, cfg)
    sys.path.insert(0, str(code / "portable"))
    import cli

    return cli.launch(root, out, req, False)


if __name__ == "__main__":
    _, root, out, method, seconds, mode, commit, kit = sys.argv
    check(mode in ("plan", "execute"), "unknown smoke mode")
    sys.exit(
        child(
            Path(root),
            Path(out),
            method,
            int(seconds),
            mode == "execute",
            commit,
            Path(kit),
        )
    )
