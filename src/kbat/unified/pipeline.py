"""Bounded same-step CPU work. Never send a request for a future policy."""

from multiprocessing.connection import wait
from concurrent.futures import ThreadPoolExecutor
import os, sys, time, subprocess
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "src.kbat.unified"
from ..common import check
from ..baseline.core import integrity
from . import telemetry as tm


def ready(active):
    pending = {child.pipe: child for child in active}
    while pending:
        pipes = wait(list(pending), timeout=3600)
        check(pipes, "rollout timeout")
        for p in pipes:
            yield pending.pop(p)


def warm(root, n, jobs, queued):
    tm.event("scoring_queue", seconds=time.monotonic() - queued, slots=len(jobs))
    with tm.span("early_scoring"):
        subprocess.run(
            [
                sys.executable,
                "-IB",
                __file__,
                str(root),
                str(n),
                ",".join(map(str, jobs)),
            ],
            env=dict(
                os.environ,
                CUDA_VISIBLE_DEVICES="",
                NVIDIA_VISIBLE_DEVICES="void",
                KBAT_APPROVED_SCORER=integrity(),
            ),
            check=True,
            timeout=1800,
            stdin=subprocess.DEVNULL,
        )


def complete(active, groups, root, n, fp, submit=warm):
    # Serialize cache writers (duplicate visible answers can cross devices).
    tasks = []
    with ThreadPoolExecutor(1) as worker:
        for child in ready(active):
            child.result("generate", n, fp)
            for task in tasks:
                if task.done():
                    task.result()
            tasks.append(
                worker.submit(submit, root, n, groups[child], time.monotonic())
            )
        with tm.span("score_drain"):
            for task in tasks:
                task.result()


def prime(root, n, positions):
    from ..baseline import reward
    from ..common import read, digest, local

    check(
        1 <= n <= 64 and 0 < len(set(positions)) == len(positions) <= 32, "early group"
    )
    bound = read(root / f"bound-{n:03}.json")
    cache = root / "reward_cache"
    cache.mkdir(exist_ok=True)
    tasks = {}
    for j in positions:
        check(0 <= j < 128, "position")
        key = bound["keys"][j]
        folder = root / "online" / f"step-{n:03}"
        envelope = read(local(folder, key + ".json"))
        r = envelope["record"]
        row = reward.rows[reward.order[n - 1]["index"][j // 8]]
        u = row["id"]
        check(
            r["key"] == key
            and digest(r) == envelope["sha"]
            and r["adapter_sha"] == bound["adapter"]
            and r["lora_id"] == n
            and r["seed"] == 100000 + (n - 1) * 128 + j
            and r["prompt_sha"] == reward.ev[u]["prompt_sha"]
            and r["cap"] == 8192,
            "early binding",
        )
        task = reward.request(row["problem"], reward.targets[u], r["token_ids"], 8192)
        if not (cache / (task[0] + ".json")).exists():
            tasks[task[0]] = task
    # Same attempt files, worker, retry loop and timeouts. The full process()
    # performs systemic failure detection over all 128 and seals the receipt.
    if tasks:
        reward.execute(list(tasks.values()), cache)


if __name__ == "__main__":
    prime(Path(sys.argv[1]), int(sys.argv[2]), list(map(int, sys.argv[3].split(","))))
