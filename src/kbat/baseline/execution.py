"""Explicit entry to device work. No device queries in plan/status/cache-only."""

import os, sys, fcntl, multiprocessing as mp
from pathlib import Path
from importlib import metadata
from ..common import check, read, sha, digest
from .core import cfg, private, inventory, archive, asset, snapshot, G
from .models import consume


def prepare(model, folder, signature):
    from .protocol_guard import verify
    verify(model)
    info = cfg(model)
    os.environ.update(
        KBAT_1024_MODEL=model,
        KBAT_DEVICE_LOCKS=str(private() / "runs/locks"),
        KBAT_WAVE=str(info["wave"]),
        KBAT_CHUNK=str(info["effective_chunk"]),
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        VLLM_HOST_IP="127.0.0.1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    check(
        len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) == 8,
        "requires eight explicitly assigned devices",
    )
    if model == G:
        for name in inventory():
            if name.startswith(G + "/imports/"):
                asset(name)
        sys.path.insert(0, str(archive() / G / "imports"))
        os.environ.update(VLLM_USE_V1="1", VLLM_ATTENTION_BACKEND="FLASH_ATTN")
    for package, version in info["env"].items():
        check(
            metadata.version(package).split("+")[0] == version, "dependency " + package
        )
    snapshot(model, True)
    from .preflight import gate

    process = mp.get_context("spawn").Process(target=gate, args=(folder, signature))
    process.start()
    process.join()
    check(process.exitcode == 0, "preflight failed")


def status(plan):
    d = Path(plan["directory"])
    if plan["mode"] == "sealed":
        return dict(status="SEALED", **plan)
    if not d.exists():
        return dict(status="ABSENT", **plan)
    saved = read(d / "plan.json")
    for k in (
        "code",
        "implementation",
        "config_sha",
        "model",
        "method",
        "directory",
        "run_id",
    ):
        check(saved[k] == plan[k], "run conflict " + k)
    if (d / "complete.json").exists():
        record = read(d / "complete.json")
        check(
            sha(record["path"]) == record["manifest_sha"]
            and consume(record["path"])["weight_id"] == record["weight_id"],
            "completion mismatch",
        )
        return dict(status="COMPLETE", result=record, **plan)
    return dict(status="UNFINISHED", **plan)


def execute(p, resume):
    check(p["mode"] == "new" and p["run_id"] != cfg(p["model"])["run"], "reserved ID")
    d = Path(p["directory"])
    d.parent.mkdir(exist_ok=True, parents=True)
    with (d.parent / "family.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        state = status(p)
        if state["status"] == "COMPLETE":
            return state["result"]
        check(
            state["status"] == ("UNFINISHED" if resume else "ABSENT"),
            "use explicit resume or a new run",
        )
        if resume:
            p = read(d / "plan.json")
        for claim in d.glob("online/*/*.claim"):
            check(claim.with_suffix(".json").is_file(), "unknown inflight trajectory")
        prepare(p["model"], d.parent / "preflight", digest(p))
        from .runtime import launch

        return launch(p, p["run_id"], resume)
