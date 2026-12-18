"""A2 worker protocol with a local admission check for reserved GPUs."""

# ruff: noqa: E402, I001
import os
from pathlib import Path
import subprocess
import sys

import g2  # noqa: F401
import generate5
import run5


def ready(devices, stage):
    info = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    stats = {
        r[0].strip(): list(map(int, r[1:]))
        for r in (line.split(",") for line in info.splitlines())
    }
    for j, gpu in enumerate(devices):
        total, free, util = stats[gpu]
        if stage in ("numina", "omni"):
            need = max(44 * 1024, 0.85 * total + 3072)
        elif stage == "worker" or j >= 4:
            need = max(43 * 1024, 0.82 * total + 3072)
        else:
            need = 20 * 1024
        if free < need or util > 10:
            return False
    return True


class Generator(generate5.Generator):
    def __init__(self, folder, gpu, log):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory(dir=folder)
        self.dir = Path(self.tmp.name)
        self.log = log.open("a")
        self.gpu = gpu
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            not in {
                "RANK",
                "LOCAL_RANK",
                "WORLD_SIZE",
                "LOCAL_WORLD_SIZE",
                "MASTER_ADDR",
                "MASTER_PORT",
                "GROUP_RANK",
                "ROLE_RANK",
                "ROLE_WORLD_SIZE",
            }
            and not k.startswith("TORCHELASTIC_")
        }
        self.p = subprocess.Popen(
            [sys.executable, "-Bu", __file__, "serve", str(self.dir), str(os.getpid())],
            start_new_session=True,
            env=dict(
                env, CUDA_VISIBLE_DEVICES=str(gpu), VLLM_WORKER_MULTIPROC_METHOD="fork"
            ),
            stdout=self.log,
            stderr=subprocess.STDOUT,
        )


if __name__ == "__main__":
    assert sys.argv[1] == "serve"
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    # Only in this dedicated child. Keep generate5.serve and sampling untouched.
    run5.available = lambda: [gpu] if ready([gpu], "worker") else []
    generate5.serve(Path(sys.argv[2]), int(sys.argv[3]))
