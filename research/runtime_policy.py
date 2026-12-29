"""Opt-in, local capability evidence. No hardware imports or side effects on import."""

import fcntl
import hashlib
import json
import math
import os
import stat
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = "kbat.capability/1"
GIB = 1 << 30
PROBES = ("shm", "gpu", "nccl")
TOOLS = (
    "hardware.py",
    "foundation.py",
    "memory_probe.py",
    "cli.py",
    "supervise.py",
    "workflow.py",
    "vendor/preflight.py",
    "vendor/target_preflight.sh",
    "vendor/gpu_probe.py",
    "vendor/probe_extra.py",
)
BASE = Path(__file__).resolve().parents[1]


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4194304), b""):
            h.update(block)
    return h.hexdigest()


def guarded(path):
    require(path.resolve() == path and path.is_file(), "missing or linked evidence")
    st = path.stat()
    require(
        st.st_uid == os.geteuid()
        and st.st_nlink == 1
        and stat.S_IMODE(st.st_mode) == 0o600
        and st.st_size < 2**20,
        "unsafe evidence",
    )
    from .journal import parse

    return parse(path.read_bytes())


def publish(path, obj):
    require(
        path.parent.resolve() == path.parent and not path.is_symlink(),
        "unsafe destination",
    )
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as tmp:
        json.dump(obj, tmp, allow_nan=False, sort_keys=True)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def exclusive(directory):
    directory.mkdir(mode=0o700, exist_ok=True)
    require(
        directory.resolve() == directory
        and directory.stat().st_uid == os.geteuid()
        and not directory.stat().st_mode & 0o077,
        "unsafe capability directory",
    )
    fd = os.open(directory / "mutex", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def reviewed(root, base=BASE):
    path = root / "stage0c/runtime-review.json"
    if not os.path.lexists(path):
        return None
    p = guarded(path)
    require(
        set(p)
        == {
            "schema",
            "review",
            "instance",
            "container",
            "ttl_days",
            "gate_sha",
            "growth_gib",
            "permit_probes",
        }
        and p["schema"] == SCHEMA
        and p["permit_probes"] is True
        and all(
            type(p[k]) is str and p[k].strip()
            for k in ("review", "instance", "container")
        )
        and type(p["ttl_days"]) is int
        and 1 <= p["ttl_days"] <= 14
        and type(p["growth_gib"]) is int
        and p["growth_gib"] >= 0
        and p["gate_sha"] == gate_sha(base),
        "unapproved runtime policy",
    )
    return p


def gate_sha(base=BASE):
    return digest(
        {
            f: file_sha(base / "research" / f)
            for f in (
                "runtime_policy.py",
                "runtime_gate.py",
                "runtime_backup.py",
                "puller.py",
                "journal.py",
                "target.py",
                "stage1/stage1.py",
                "stage1/preflight.py",
                "job.py",
                "control.py",
                "accept.py",
                "source.py",
                "bindings.py",
            )
        }
    )


def classify(name):
    # Unknown/new executables never get the docs-only shortcut.
    if name.endswith(".md") and (name.startswith("docs/") or "/" not in name):
        return "docs"
    if name.startswith(
        ("research/runtime_", "research/stage1/", "portable/vendor/")
    ) or name in (
        "research/target.py",
        "portable/hardware.py",
        "portable/memory_probe.py",
    ):
        return "hardware"
    if name.startswith(
        (
            "configs/",
            "research/isdpo/",
            "src/kbat/grpo",
            "src/kbat/router",
            "src/kbat/baseline/loss",
            "src/kbat/baseline/routing",
            "src/kbat/baseline/native",
        )
    ):
        return "science"
    if name.startswith(
        ("research/deploy", "research/release", "research/update", "research/restore")
    ):
        return "deployment"
    return "execution"


def scopes(entries):
    groups = {}
    for name, oid in entries.items():
        groups.setdefault(classify(name), {})[name] = oid
    return {key: digest(value) for key, value in groups.items()}


def clock():
    return [time.time(), time.clock_gettime(time.CLOCK_BOOTTIME)]


def age(start, now):
    require(
        len(start) == len(now) == 2
        and all(
            type(t) in (float, int) and math.isfinite(t) and t > 0
            for t in [*start, *now]
        ),
        "invalid clocks",
    )
    wall, elapsed = (b - a for a, b in zip(start, now))
    require(min(wall, elapsed) >= 0 and abs(wall - elapsed) <= 5, "clock discontinuity")
    return max(wall, elapsed)


def capability(report, host, policy):
    ids = list("01234567")
    require(
        report["train"] + report["rollout"] == ids
        and report["train"] == ids[:4]
        and set(report["cards"]) == set(ids)
        and report["topology"].strip()
        and len({x["uuid"] for x in report["cards"].values()}) == 8,
        "bad mapping",
    )
    return digest(
        dict(
            schema=SCHEMA,
            instance=policy["instance"],
            container=policy["container"],
            host=host,
            gpu=[
                [
                    report["cards"][i][k]
                    for k in ("uuid", "pci", "model", "total", "driver", "compute")
                ]
                for i in ids
            ],
            topology=report["topology"],
            port=report["port"],
            toolchain=report["toolchain"],
            software=report["software"],
            gate=policy["gate_sha"],
        )
    )


def live(report, cores, disk, growth, formal):
    m = report["memory"]
    require(
        report["status"] == "CAPACITY_ONLY"
        and report["device_queries"] is True
        and m["cgroup"]
        and m["headroom"] >= 104 * GIB
        and m["shm_free"] >= 96 * GIB
        and m["shm_inodes"] > 32
        and cores >= 8,
        "insufficient CPU/RAM/IPC",
    )
    require(
        disk >= max(200 if formal else 30, growth) * GIB, "insufficient disk for growth"
    )
    require(
        all(c["free"] >= 0.82 * c["total"] + 4096 for c in report["cards"].values()),
        "insufficient framebuffer",
    )


def verify_results(results):
    require(set(results) == set(PROBES), "missing probe")
    shm = results["shm"]
    require(
        shm["kind"] == "shm"
        and shm["bytes"] == 72 * GIB
        and shm["allocated"] >= 72 * GIB
        and shm["workers"] == 2
        and results["gpu"] == dict(devices=8, stack="cu124", ipc=True)
        and results["nccl"] == dict(ranks=8, all_reduce=36),
        "incomplete probe evidence",
    )


def prior_clean(body):
    p = Path(body["attempt"])
    capacity = guarded(p / "capacity.json")
    decision = capacity["runtime_admission"]
    released = guarded(p / "released.json")
    ids = list("01234567")
    require(
        decision["key"] == body["key"]
        and decision["checked"] == body["last"]
        and decision["issued"] == body["start"]
        and decision["reusable"] is True
        and set(released) == set(capacity["cards"]) == set(ids)
        and len({released[i]["uuid"] for i in ids}) == 8
        and all(released[i]["uuid"] == capacity["cards"][i]["uuid"] for i in ids),
        "unverified release or decision",
    )
    s = guarded(p / "status.json")
    require(
        s["token"] == p.name
        and s["status"] in ("SUCCEEDED", "PAUSED")
        and s["ended"]
        and s["children_clean"] is True
        and not s.get("release_error"),
        "unclean prior attempt",
    )


def lookup(path, key, days, now, epoch):
    try:
        doc = guarded(path)
        body = doc["body"]
        require(
            doc["sha256"] == digest(body)
            and body["schema"] == SCHEMA
            and body["key"] == key
            and type(body["days"]) is int
            and 1 <= body["days"] <= 14
            and body["state"] == "VERIFIED"
            and body["epoch"] == epoch,
            "wrong capability",
        )
        verify_results(body["results"])
        require(
            age(body["start"], now) < min(days, body["days"]) * 86400
            and age(body["last"], now) <= age(body["start"], now),
            "expired capability",
        )
        prior_clean(body)
        return body
    except (
        OSError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        IndexError,
    ):
        return None


def admit(directory, attempt, policy, observe, probe, now=clock, seed=None, epoch=None):
    """Use only under the supervisor lock. A crash leaves a denial or an unclean owner."""
    with exclusive(directory):
        path = directory / "capability.json"
        # Invalidate before doing anything fallible. Never renew the original start on a hit.
        start = now()
        old = directory / "previous.json"
        if os.path.lexists(path):
            require(not path.is_symlink(), "linked capability")
            os.replace(path, old)
        else:
            old = None
        publish(path, {"state": "CHECKING", "attempt": str(attempt)})
        key, observable = observe()
        prior = (
            lookup(old, key, policy["ttl_days"], now(), epoch)
            if old and observable
            else None
        )
        if seed is not None:
            began, results = seed(key)
            age(began, now())
            reason = "current-smoke"
        elif prior is not None:
            began, results, reason = prior["start"], prior["results"], "hit"
        else:
            began, results, reason = start, probe(), "full-check"
            after, still = observe()
            require(after == key, "environment changed during qualification")
            observable = observable and still
        verify_results(results)
        days = prior["days"] if reason == "hit" else policy["ttl_days"]
        end = now()
        require(
            age(began, end) < min(days, policy["ttl_days"]) * 86400,
            "expired during gate",
        )
        body = dict(
            schema=SCHEMA,
            key=key,
            attempt=str(attempt),
            start=began,
            last=end,
            days=days,
            epoch=epoch,
            results=results,
            state="VERIFIED" if observable else "ONE_SHOT",
        )
        publish(path, dict(body=body, sha256=digest(body)))
        return dict(
            decision=reason, key=key, reusable=observable, issued=began, checked=end
        )
