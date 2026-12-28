"""Run in CPU mode. All mutations are confined to the new test directory."""

import os, sys, json, copy, itertools, subprocess as sp, tempfile, time
from pathlib import Path

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
from research import source, records as r, control
from src.kbat.common import read, write, sha, digest
from src.kbat.baseline import core

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""


def deny(fn, reason=""):
    try:
        fn()
    except (ValueError, FileExistsError, KeyError, TypeError) as e:
        assert reason in str(e), str(e)
    else:
        raise AssertionError("missing rejection " + reason)


def cpu(t):
    cfg = base / "configs/research/example.json"
    a = control.parse(["plan", "--config", str(cfg)])
    m = control.resolve(a)
    assert (
        m["method"],
        m["config"]["budget"]["slots"],
        m["config"]["recipe"]["steps"],
    ) == ("m1", 8192, 64)
    assert (
        m["axes"]["epoch"] == 1 and m["axes"]["batch"] == 16 and m["axes"]["group"] == 8
    )
    assert len({r.ident(k) for k in ("lab", "vast") for _ in range(1000)}) == 2000
    for k in (
        "epoch",
        "seed",
        "router",
        "ema_enabled",
        "group_size",
        "loss",
        "is_max",
        "learning_rate",
    ):
        a.config = t / (k + ".json")
        write(a.config, read(cfg) | {k: 1}, True)
        deny(lambda: control.resolve(a), "unsupported")
    for site in ("lab", "vast"):
        for method in r.METHODS:
            c = r.config(core.Q, method, "level1", site)
            assert c["platform"]["train"] == [0, 1, 2, 3] and c["platform"][
                "rollout"
            ] == [4, 5, 6, 7]
            assert c["recipe"] == r.config(core.Q, method, "level1", "lab")["recipe"]
            if method in r.ISD_METHODS:
                assert c["budget"]["shared_first"] == 128
    deny(lambda: r.config(core.G, "m1", "level1", "vast"), "BLOCKED")
    deny(lambda: r.config(core.G, "isdpo", "level1", "lab"), "requires")
    deny(lambda: r.config(core.Q, "isdpo", "level2", "lab"), "requires")
    for opt in [
        ["--execute-formal"],
        ["--confirm-exclusive-gpu"],
        ["--execute-formal", "--confirm-exclusive-gpu"],
        ["--timeout", "0"],
    ]:
        deny(lambda: control.guard(control.parse(["train", "--method", "m1", *opt])))
    assert control.main(control.parse(["train", "--method", "m1"]))["run"] == False
    assert r.compare(m, m)["status"] == "INSUFFICIENT_EVIDENCE"
    m.update(
        status="COMPLETE",
        environment=dict(
            gpu="RTX",
            driver="d",
            versions={"torch": "test"},
            cuda="test",
            attention="test",
        ),
    )
    m["environment_id"] = digest(m["environment"])
    n = copy.deepcopy(m)
    n.update(id=r.ident("vast"), server="vast")

    def compare(status, vary=()):
        out = r.compare(m, n, vary)
        assert out["status"] == status, (
            status,
            out["status"],
            {k: v["reason"] for k, v in out["fields"].items() if v["reason"] != "SAME"},
        )

    compare("MATCHED_PROTOCOL")
    saved = copy.deepcopy(n["axes"]["evaluation"])
    n["axes"]["evaluation"].pop("suite")
    compare("INSUFFICIENT_EVIDENCE")
    n["axes"]["evaluation"] = saved
    n["axes"]["method"] = "GRPO-only"
    compare("MATCHED_PROTOCOL", ["method"])
    compare("TRAINING_PROTOCOL_MISMATCH")
    n["axes"]["method"] = "M1"
    n["environment"]["gpu"] = "L40S"
    compare("MATCHED_PROTOCOL_CROSS_PLATFORM")
    n["axes"]["evaluation"]["suite"] = "level2"
    compare("EVAL_MISMATCH")
    n["axes"]["batch"] = 8
    compare("TRAINING_PROTOCOL_MISMATCH")
    n["axes"] = copy.deepcopy(m["axes"])
    n["environment"]["cuda"] = r.UNKNOWN
    compare("INSUFFICIENT_EVIDENCE")
    n["environment"] = copy.deepcopy(m["environment"])
    n["axes"]["seed"] += 1
    compare("MATCHED_PROTOCOL", ["seed"])
    n["axes"]["reward"] = "other"
    compare("TRAINING_PROTOCOL_MISMATCH", ["method", "seed"])
    deny(lambda: r.compare(m, n, ["anything"]))
    loc = t / "local"
    dst = t / "dst"
    assert r.put(loc, m) == "imported" and r.get(loc, m["id"]) == m
    assert r.put(loc, m) == "duplicate"
    deny(lambda: r.put(loc, m | dict(name="other")), "collision")
    deny(lambda: r.put(loc, m | dict(id="../oops")))
    for tier in (1, 2, 3):
        sub = t / str(tier)
        if tier > 1:
            p = t / "payload/jobs" / m["id"] / "source/runs/train/1024"
            if tier == 2:
                write(p / "final/model.json", {"test": True})
                for i in (1, 2):
                    write(p / ("state-%03d.pt" % i), "sample")
                write(p / "debug.json", "sample")
                write(p / "home/.env", "exclude")
        result = r.export(t / "payload", m, sub, tier)
        assert result["files"] in ({1: 2, 2: 4, 3: 6}[tier],)
        assert r.ingest(dst, sub) == ("imported" if tier == 1 else "duplicate")
        write(sub / "summary.json", "corruption")
        deny(lambda: r.ingest(dst, sub), "integrity")
    deny(lambda: r.export(loc, m | dict(status="RUNNING"), t / "active", 1), "active")
    print(
        "CPU_PASS 2000 IDs, 10 site/method configs, guards, 5 comparison classes, three tiers, collisions and integrity",
        flush=True,
    )


def git_test(t, target, kit):
    git = source.git

    def change(repo, label):
        f = repo / "research/isdpo/kernel.py"
        f.write_text(f.read_text() + "\n# " + label + "\n")
        deny(lambda: source.snapshot(t / "dirty", repo), "dirty")
        git(repo, "add", "--", "research/isdpo/kernel.py")
        git(
            repo,
            "-c",
            "user.name=local-test",
            "-c",
            "user.email=offline@localhost",
            "commit",
            "-qm",
            label,
        )
        return source.inspect(repo)["commit"]

    lab = t / "lab"
    vast = t / "vast"
    job = t / "job"
    start = source.snapshot(lab)
    source.snapshot(job, lab)
    original = sha(job / "research/isdpo/kernel.py")
    new = change(lab, "isolated lab edit")
    source.snapshot(vast, lab)
    assert (
        source.inspect(vast)["commit"] == new
        and sha(job / "research/isdpo/kernel.py") == original
    )

    def compat(site):
        env = dict(os.environ, KBAT_PYTHON=str(target / "runtime/env/bin/python"))
        out = json.loads(
            sp.check_output(
                [
                    site / "kbatctl",
                    "compat",
                    "--root",
                    target,
                    "--kit",
                    kit,
                    "--platform",
                    "vast",
                ],
                env=env,
            )
        )
        assert (
            out["commit"] == source.describe(site)["commit"]
            and "4343" in out["restored"]
        )

    compat(vast)
    back = change(vast, "isolated vast edit")
    source.snapshot(t / "back", vast)
    assert (
        source.inspect(t / "back")["commit"] == back
        and source.inspect(lab)["commit"] == new
    )
    source.snapshot(t / "rollback", job)
    assert (
        source.inspect(t / "rollback")["commit"] == start["commit"]
        and sha(job / "research/isdpo/kernel.py") == original
    )
    # Two diverging siblings must not fast-forward over one another.
    conflict = change(lab, "separate divergent edit")
    git(lab, "fetch", "--quiet", "--no-tags", str(vast), "HEAD")
    assert (
        sp.run(
            ["git", "-C", lab, "merge", "--ff-only", "FETCH_HEAD"], capture_output=True
        ).returncode
        != 0
    )
    assert source.describe(lab)["commit"] == conflict
    f = lab / "research/isdpo/kernel.py"
    f.write_text(f.read_text() + "\nimport deliberately_unavailable_dependency\n")
    git(lab, "add", "--", "research/isdpo/kernel.py")
    git(
        lab,
        "-c",
        "user.name=local-test",
        "-c",
        "user.email=offline@localhost",
        "commit",
        "-qm",
        "negative fixture",
    )
    deny(lambda: source.inspect(lab), "new dependency")
    # The two arms of this test must have independent starting points.
    # An edited loss kernel is already rejected before the router is checked.
    def probe_plan(site):
        return sp.run(
            [site / "kbatctl", "plan", "--method", "m1", "--assets", core.private()],
            capture_output=True,
            text=True,
        )

    probe = probe_plan(vast)
    assert probe.returncode == 3 and "kernel.py" in probe.stderr, probe.stderr
    assert probe_plan(job).returncode == 0
    pin = job / "src/kbat/router_b.py"
    pin.write_text(pin.read_text() + "\n# tamper\n")
    probe = probe_plan(job)
    assert probe.returncode == 3 and "router_b.py" in probe.stderr, probe.stderr
    print(
        json.dumps(
            dict(
                sync="CPU_PASS",
                base=start["commit"],
                lab=new,
                vast=back,
                conflict=conflict,
                rollback=start["commit"],
                dependency="rejected",
                router_drift="rejected",
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    t = Path(sys.argv[1])
    t.mkdir(exist_ok=False)
    cpu(t)
    if len(sys.argv) > 2:
        git_test(t, Path(sys.argv[2]), Path(sys.argv[3]))
