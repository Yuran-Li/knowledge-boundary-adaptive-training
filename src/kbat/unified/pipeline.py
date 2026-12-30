"""Bounded same-step CPU work. Never send a request for a future policy."""

from multiprocessing.connection import wait
from concurrent.futures import ThreadPoolExecutor
import os, sys, time, subprocess
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "src.kbat.unified"
from ..common import check, read
from . import epochs
from ..baseline import scoring_client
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


def score_later(root, arm, n, budget):
    subprocess.run(
        [sys.executable, "-IB", __file__, str(root), str(n), arm, str(budget)],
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


def score_batch(root, arm, n):
    if n <= epochs.BATCHES:
        return scoring_client.score_batch(root, dict(arm=arm), n)
    score_later(root, arm, n, 8192)
    scoring_client.pending.append(
        scoring_client.background.submit(score_later, root, arm, n, 4096)
    )


def diagnostics(root, arm, end):
    scoring_client.diagnostics(root, dict(arm=arm), min(end, epochs.BATCHES))
    for n in range(epochs.BATCHES + 1, end + 1):
        if not (root / f"graded-4k-{n:03}.json").exists():
            score_later(root, arm, n, 4096)


def scoring_order(root, n, reward):
    if n <= epochs.BATCHES:
        return reward.order
    ident = read(root / "binding.json")["identity"]
    check(n <= epochs.total(ident), "score after training plan")
    return epochs.order_for(
        reward.order, ident["runtime"]["epochs"], reward.cfg("common")["seed"]
    )


class ScorePaths:
    """Keep all step evidence in place, but isolate the frozen grader's content cache."""

    def __init__(self, root, step):
        self.root, self.step = root, step

    def __truediv__(self, name):
        if name == "reward_cache":
            return epochs.reward_cache(self.root, self.step)
        return self.root / name


def grade_later(root, n, arm, budget):
    # This isolated CPU worker serves exactly one request. Native-Minimal, B/1,
    # template, attempt handling and both score views remain the pinned implementation.
    from ..baseline import reward

    check(
        n > epochs.BATCHES
        and budget in (4096, 8192)
        and arm in reward.cfg(reward.model)["arms"].values(),
        "score scope",
    )
    reward.order = scoring_order(root, n, reward)
    reward.process(ScorePaths(root, n), arm, n, root / f"score-{n:03}.json", budget)


def prime(root, n, positions):
    from ..baseline import reward
    from ..common import read, digest, local

    check(1 <= n and 0 < len(set(positions)) == len(positions) <= 32, "early group")
    bound = read(root / f"bound-{n:03}.json")
    order = scoring_order(root, n, reward)
    cache = epochs.reward_cache(root, n)
    cache.mkdir(parents=True, exist_ok=True)
    tasks = {}
    for j in positions:
        check(0 <= j < 128, "position")
        key = bound["keys"][j]
        folder = root / "online" / f"step-{n:03}"
        envelope = read(local(folder, key + ".json"))
        r = envelope["record"]
        row = reward.rows[order[n - 1]["index"][j // 8]]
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
    if len(sys.argv) == 5:
        grade_later(Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
    else:
        prime(
            Path(sys.argv[1]), int(sys.argv[2]), list(map(int, sys.argv[3].split(",")))
        )
