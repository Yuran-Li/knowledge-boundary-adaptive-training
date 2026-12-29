"""Offline regression. Use the real vLLM process launcher and cache, without a model."""
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def cache_test():
    import cachetools
    import torch
    from vllm.lora.models import LoRALRUCache
    from src.kbat.engine import compatibility

    assert Path(cachetools.__file__).resolve().is_relative_to(Path(sys.prefix))
    assert not torch.cuda.is_initialized()
    removed = []
    cache = LoRALRUCache(2, removed.append)
    cache.put(1, "one")
    cache.put(2, "two")
    cache.touch(1)
    assert list(cache.order) == [2, 1]
    cache.put(3, "three")
    assert removed == [2] and list(cache.order) == [1, 3]
    assert cache.get(1) == "one" and list(cache.order) == [3, 1]
    cache.put(3, "updated")
    assert list(cache.order) == [1, 3] and cache.get(3) == "updated"
    cache.put(4, "four")
    assert removed == [2, 1] and list(cache.order) == [3, 4]
    method = cachetools.LRUCache._LRUCache__update
    assert method is cachetools.LRUCache._LRUCache__touch
    compatibility()
    compatibility()
    assert cachetools.LRUCache._LRUCache__update is method
    assert list(cache.order) == [3, 4] and not torch.cuda.is_initialized()
    return dict(cache=cachetools.__file__, evictions=removed, pid=os.getpid())


def child(input_path, output_path, report):
    assert mp.get_start_method() == "spawn"
    assert sys.modules["__main__"].__name__ == "__mp_main__"
    assert os.environ["KBAT_ENGINE_CHILD"] == "1" and not mp.active_children()
    try:
        record = cache_test()
    except AttributeError as exc:
        if "LoRALRUCache" not in str(exc) or "_LRUCache__update" not in str(exc):
            raise
        record = dict(error=str(exc), pid=os.getpid())
    Path(report).write_text(json.dumps(record))


def run():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES") and not os.environ.get("KBAT_STAGE0C_JOB")
    os.environ.update(VLLM_WORKER_MULTIPROC_METHOD="spawn", KBAT_ENGINE_CHILD="1")
    sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
    from src.kbat.engine import compatibility
    compatibility()
    print("PARENT", cache_test(), flush=True)
    from vllm.v1.utils import BackgroundProcHandle

    target = importlib.import_module(Path(__file__).stem).child
    old = sys.modules["__main__"].__file__
    previous = sys.argv[1:] == ["--expect-original-error"]
    assert previous or not sys.argv[1:]
    for entry in ("portable/job.py", "scripts/kbat.py", "research/native_worker.py"):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            report = folder / "result.json"
            # spawn re-executes the selected production entry as __mp_main__.
            sys.modules["__main__"].__file__ = str(ROOT / entry)
            try:
                handle = BackgroundProcHandle(str(folder / "in"), str(folder / "out"),
                                              "EngineCore_CPU", target, dict(report=str(report)))
            finally:
                sys.modules["__main__"].__file__ = old
            try:
                handle.proc.join(120)
                assert handle.proc.exitcode == 0, (entry, handle.proc.exitcode)
                item = json.loads(report.read_text())
                assert item["pid"] == handle.proc.pid != os.getpid()
                print(entry, item, flush=True)
                assert ("error" in item) == (previous and entry == "portable/job.py")
            finally:
                handle.shutdown()
    assert not mp.active_children()
    print("ORIGINAL_REPRODUCED" if previous else "LORA_SPAWN_CPU_PASS")


if __name__ == "__main__":
    run()
