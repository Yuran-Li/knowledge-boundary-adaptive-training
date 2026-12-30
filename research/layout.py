"""Stable paths only. Path planning does not create directories or authorize execution."""

import os
import subprocess
from pathlib import Path
from .journal import direct, name
from src.kbat.common import ROOT, check

VAST = Path("/workspace/k")


def base(platform="lab", root=None):
    if root:
        return direct(root)
    if platform == "vast":
        return direct(os.environ.get("KBAT_DEPLOY_ROOT", VAST))
    check(platform == "lab", "unknown platform")
    if "KBAT_ARTIFACTS_ROOT" in os.environ:
        return direct(os.environ["KBAT_ARTIFACTS_ROOT"])
    common = Path(
        subprocess.check_output(
            [
                "git",
                "-C",
                ROOT,
                "rev-parse",
                "--path-format=absolute",
                "--git-common-dir",
            ],
            text=True,
        ).strip()
    )
    return direct(common.parent.parent / "kbat-artifacts")


def paths(root, run, generation="g0", attempt="first", kind="runs"):
    check(kind in ("runs", "dev", "validation"), "unknown workload")
    r = direct(root)
    run, generation, attempt = map(name, (run, generation, attempt))
    folder = r / kind / run / generation
    return {
        k: direct(v)
        for k, v in dict(
            store=folder / "train",
            backup=r / "backup" / kind / run / generation,
            attempt=folder / "attempts" / attempt,
            logs=r / "logs" / kind / run / generation / attempt,
            tmp=r / "tmp" / kind / run / generation / attempt,
            ledger=r / "runs" / ".ledger",
            cache=r / "cache",
            source=r / "releases" / "code",
        ).items()
    }


def records(platform, root, kind, gen=None):
    path = base(platform, root) / kind / "records"
    return direct(path / name(gen) if gen else path)
