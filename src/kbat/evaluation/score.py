"""Batch math scoring in isolated interpreters with separate distribution locks."""

import os, sys, subprocess, json
from ..common import ROOT, check, sha, read, local, js
from functools import lru_cache


@lru_cache
def distribution(name, root=ROOT):
    p = local(root, "third_party/" + name)
    lock = p / "distribution.json"
    check(
        sha(lock) == read(ROOT / "configs/eval/dependencies.json")[name], "scorer lock"
    )
    for k, v in read(lock).items():
        check(sha(local(p, k)) == v, "scorer distribution " + k)
    return p


def score(bench, rows):
    name = "mv080" if bench == "Verified400" else "mv090"
    path = distribution(name)
    cmd = [
        sys.executable,
        "-IB",
        str(ROOT / "scripts/grade_worker.py"),
        str(path),
        bench,
    ]
    try:
        p = subprocess.run(
            cmd,
            input=js(rows),
            text=True,
            capture_output=True,
            timeout=60,
            env=dict(
                os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void"
            ),
        )
        check(p.returncode == 0, "scorer worker " + p.stderr[-700:])
        result = json.loads(p.stdout)
        check(len(result) == len(rows), "score count")
        return result
    except subprocess.TimeoutExpired:
        if len(rows) == 1:
            return [dict(status="timeout", correct=None, parsed=False)]
        n = len(rows) // 2
        return score(bench, rows[:n]) + score(bench, rows[n:])
