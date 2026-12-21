"""Only called after explicit authorization with a preassigned device list."""

import os, fcntl, time, subprocess
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from .common import ROOT, check


def candidates(info, apps, env):
    processes = defaultdict(set)
    for uid, pid in apps:
        processes[uid].add(pid)
    allowed = {}
    for i, uid, used, total, free, util in info:
        if not all(v.isdigit() for v in (i, used, total, free)) or int(total) <= 0:
            continue
        if processes[uid] or util != "0" or int(free) < 0.82 * int(total) + 4096:
            continue
        for k in (
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "SLURM_JOB_GPUS",
            "SLURM_STEP_GPUS",
        ):
            v = env.get(k, "all")
            if v != "all" and i not in v.split(",") and uid not in v.split(","):
                break
        else:
            # Require two idle observations, including on lightly used devices.
            allowed[i] = (uid, tuple(sorted(processes[uid])))
    return allowed


def envgpu(i):
    return dict(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=str(i),
        VLLM_HOST_IP="127.0.0.1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
    )


@contextmanager
def reserve(n):
    ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    check(
        len(ids) == n == len(set(ids)) and all(i.isdigit() for i in ids),
        "explicit assigned devices required",
    )

    def query(q):
        return [
            list(map(str.strip, s.split(",")))
            for s in subprocess.check_output(
                ["nvidia-smi", "--query-" + q, "--format=csv,noheader,nounits"],
                text=True,
            ).splitlines()
            if s.strip()
        ]

    def observe():
        info = query(
            "gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu"
        )
        ok = candidates(info, query("compute-apps=gpu_uuid,pid"), os.environ)
        check(set(ids) <= ok.keys(), "device unavailable")
        return [ok[k] for k in ids]

    with ExitStack() as stack:
        first = observe()
        # A site can share this lock namespace across independent worktrees.
        from pathlib import Path

        locks = Path(os.environ.get("KBAT_DEVICE_LOCKS", ROOT / "runs/locks"))
        locks.mkdir(exist_ok=True, parents=True)
        for i in ids:
            for p in [locks / "gpu.lock", locks / f"gpu-{i}.lock"]:
                f = stack.enter_context(p.open("a"))
                fcntl.flock(
                    f,
                    (fcntl.LOCK_SH if p.name == "gpu.lock" else fcntl.LOCK_EX)
                    | fcntl.LOCK_NB,
                )
        time.sleep(5)
        check(first == observe(), "allocation changed")
        yield ids
