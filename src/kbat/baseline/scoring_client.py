"""The actor, sampler and rank workers never import the reward implementation."""

import os, sys, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .core import integrity

background = ThreadPoolExecutor(1)
pending = []


def score(dest, arm, step, budget):
    subprocess.run(
        [
            sys.executable,
            "-IB",
            str(Path(__file__).with_name("reward.py")),
            str(dest),
            arm,
            str(step),
            str(budget),
        ],
        env=dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            NVIDIA_VISIBLE_DEVICES="void",
            KBAT_APPROVED_SCORER=integrity(),
        ),
        stdin=subprocess.DEVNULL,
        check=True,
        timeout=1800,
    )


def score_batch(dest, c, step):
    score(dest, c["arm"], step, 8192)
    pending.append(background.submit(score, dest, c["arm"], step, 4096))


def diagnostics(dest, c, end):
    for task in pending:
        task.result()
    for step in range(1, end + 1):
        if not (dest / f"graded-4k-{step:03}.json").exists():
            score(dest, c["arm"], step, 4096)
