"""One-way imports from the local A2 worktree. Never redirect A2's training OUT."""

import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "phase5a_kbat"))
import data5 as a  # noqa: E402

PARENT = "e813f2d545a4337bb1d6c24461b6c9e14636da5df8cb179311e467dddcc3d38d"
D2 = a.ARCHIVE / "phase6a_guidance_credit"
digest = a.base.digest
dump = a.dump


def load(path):
    return json.loads(path.read_text())


def output():
    assert __debug__ and ROOT == Path(os.environ["KBAT_RUN_DIR"]).resolve()
    assert (
        ROOT.name == "workspace"
        and ROOT.parent.parent == Path(os.environ["KBAT_RUNS"]).resolve()
    )
    assert not ROOT.is_relative_to(Path(os.environ["KBAT_HISTORY"]).resolve())
    return ROOT.parent / "outputs"


def identity():
    out = output()
    receipt = load(out.parent / "run.json")
    return dict(
        run_id=receipt["run_id"],
        commit=receipt["commit"],
        protocol=digest(out / "protocol.json"),
    )


def local_modules():
    paths = {}
    for name in (
        "data5",
        "settings",
        "common",
        "train",
        "reward",
        "trainer5",
        "routing",
        "objectives",
        "checkpoint5",
        "generate5",
        "evaluation5",
        "evaluate4b",
        "common_e2",
        "eaft",
        "run5",
    ):
        if name in sys.modules:
            paths[name] = str(
                Path(sys.modules[name].__file__).resolve().relative_to(ROOT)
            )
    assert all(
        not Path(p).resolve().is_relative_to(Path(os.environ["KBAT_HISTORY"]).resolve())
        for p in sys.path
    )
    return paths
