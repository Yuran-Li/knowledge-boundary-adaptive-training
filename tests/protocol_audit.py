"""Collect only aggregate historical evidence. No prompts, paths or predictions."""

import sys, json, os, subprocess as sp, collections
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo / "tests"), str(repo)]
import research_components as checks
from research import records as r
from src.kbat.baseline import core
from src.kbat.common import read, sha, digest

assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def collect():
    root = core.private()
    lock = read(r.CFG / "native-b-v1.json")
    out = dict(
        rule=lock["rule"], pin=lock["pin"], guard=digest(lock), projects={}, arms={}
    )
    for record in r.history(root):
        origin = record["origin"]
        name = origin["run"]
        d = root / "runs/research" / name
        commit = record["source"]["commit"]
        policy = record["axes"]["method"]
        w = d / "worktree"
        h = w / "src/kbat"
        assert (
            sp.check_output(["git", "-C", w, "rev-parse", "HEAD"], text=True).strip()
            == commit
        )
        assert (
            sha(d / "reward_pin.json") == lock["pin"]
            and record["axes"]["reward"] == lock["rule"]
        )
        for f, v in read(d / "reward_pin.json")["files"].items():
            assert sha(f) == v == lock["historical"][Path(f).name]
        assert sha(h / "phase1_routing.py") == lock["historical"]["phase1_routing.py"]
        assert sha(d / "nm_worker.py") == lock["historical"]["nm_worker.py"]
        out["projects"][name] = dict(
            commit=commit,
            protocol=origin["protocol_sha"],
            code={
                k.name: sha(k)
                for k in (
                    d / "nm_worker.py",
                    d / "train_score.py",
                    h / "phase1_routing.py",
                    h / "g8.py",
                )
            },
        )
        train = w / "runs/train" / (name + "-" + origin["arm"])
        counts = collections.Counter()
        digests = []
        for f in sorted(train.glob("commit-???.json")):
            c = read(f)
            n = "%03d" % c["step"]
            step = train / ("step-" + n + ".json")
            grade = train / ("graded-" + n + ".json")
            diag = train / ("graded-4k-" + n + ".json")
            assert sha(step) == c["row"] and sha(grade) == c["scoring"]
            row = read(step)
            rr = read(grade)
            short = read(diag)
            assert rr["rewards"] == row["rewards"] and rr["actions"] == row["actions"]
            checks.receipt(rr, row, policy)
            checks.receipt(short, None, policy)
            counts.update(rr["actions"])
            digests.append([sha(f), sha(step), sha(grade), sha(diag)])
        assert (
            len(digests) == record["steps"]
            and sum(counts.values()) == 16 * record["steps"]
        )
        out["arms"][record["model"] + "/" + record["method"]] = dict(
            plan=origin["plan_sha"],
            config=digest(record["config"]),
            chain=digest(digests),
            last=origin["last_sha"],
            order=record["axes"]["order"],
            steps=len(digests),
            actions=dict(counts),
            status=record["status"],
            questions=sum(counts.values()),
        )
    assert len(out["projects"]) == 3 and len(out["arms"]) == 7
    return out


if __name__ == "__main__":
    print(json.dumps(collect(), indent=2, sort_keys=True))
