"""Single-device validation only. Use the existing locked G0 lease when explicitly requested."""

import os
import runpy
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from ..common import sha
from ..devices import reserve


@contextmanager
def diagnostic_device(shared_lease):
    if shared_lease is None:
        with reserve(1):
            yield
        return
    assert __debug__ and os.environ.get("KBAT_DEVICE_LOCKS")
    assert (
        sha(shared_lease)
        == "a155d8c22c6fbc882d72154116f251b92ab8c2b6f3f8e561f5d7d1e309efa08c"
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    try:
        old = runpy.run_path(str(shared_lease))
    finally:
        sys.path.pop(0)

    def query(q):
        s = subprocess.check_output(
            ["nvidia-smi", "--query-" + q, "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        return [
            list(map(str.strip, line.split(",")))
            for line in s.splitlines()
            if line.strip()
        ]

    i = os.environ["CUDA_VISIBLE_DEVICES"]
    assert i.isdigit() and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID"
    available = old["eligible"](
        query("gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu"),
        query("compute-apps=gpu_uuid,pid"),
        os.environ,
    )
    if i not in available:
        raise ValueError("device unavailable")
    with old["lease"](i, available[i], query):
        import torch

        assert torch.cuda.device_count() == 1
        props = torch.cuda.get_device_properties(0)
        assert str(props.uuid).lower().removeprefix("gpu-") == available[i][
            0
        ].lower().removeprefix("gpu-")
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 30 * 1024**3 / props.total_memory)
        )
        print(
            "G0 lease",
            i,
            props.name,
            "existing processes",
            len(available[i][1]),
            "allocator cap 30 GiB",
            flush=True,
        )
        yield
