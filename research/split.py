"""One-shot admission and a Lab-issued, single-use challenge for a single host."""

from pathlib import Path
import os, time, secrets
from . import journal as j, layout
from src.kbat.common import check, digest

ARM = "isdpo-kbat"
SLOTS = ["grpo", "m1", "m1-f", "m1-f", ARM, ARM]
# Independent of --store, deployment and checkout. Never reset on retry.
# Never allow a different --root to bypass a consumed machine budget.
_legacy = Path("/workspace/.kbat-split-admission")
HOME = _legacy if os.path.lexists(_legacy) else layout.VAST / ".kbat-split-admission"
BOOT = Path("/proc/sys/kernel/random/boot_id")


def challenge(path):
    # A one-time release nonce, never an SSH credential. Only its commitment
    # is communicated before the Lab has verified and materialized batch one.
    nonce = secrets.token_hex(32)
    j.put(j.direct(path), dict(nonce=nonce), True)
    return dict(smoke_id=digest(nonce))


def certify(c, vault, dest, challenge_file, point):
    from .continuity import materialize

    check(j.pointer(vault) == j.h(point), "missing Lab VERIFIED")
    m, _ = j.verify(vault, point, c["identity"])
    i = m["identity"]
    nonce = j.h(j.get(challenge_file)["nonce"])
    check(
        i["run"] == digest(nonce)
        and i["method"] == ARM
        and i["scope"] == "split"
        and m["batch"] == 1
        and not m["inflight"]
        and m["parent"] is None
        and m["phase"] == "paused",
        "not this split",
    )
    j.put(challenge_file.with_suffix(".issued"), dict(point=point), True)
    r = materialize(vault, c["identity"], dest, point)
    check(j.pointer(vault) == point, "source advanced")
    j.put(
        dest / "LAB_VERIFIED",
        dict(point=point, receipt=r["receipt"], nonce=nonce),
        True,
    )
    return r


def create(home, sid, root, out, commit, seconds, devices):
    check(300 <= seconds <= 7200, "deadline")
    t = time.time()
    v = dict(
        id=j.h(sid),
        root=str(root),
        out=str(out),
        commit=commit,
        boot=BOOT.read_text(),
        started=t,
        deadline=t + seconds,
        start_monotonic=time.monotonic(),
        max_seconds=seconds,
        allocation=devices,
        slots=SLOTS,
    )
    j.put(home / "budget", v, True)
    return v


def remaining(v):
    check(
        v["boot"] == BOOT.read_text()
        and v["slots"] == SLOTS
        and 300 <= v["max_seconds"] <= 7200
        and v["deadline"] == v["started"] + v["max_seconds"],
        "budget identity",
    )
    left = min(
        v["deadline"] - time.time(),
        v["start_monotonic"] + v["max_seconds"] - time.monotonic(),
    )
    check(0 < left <= 7200, "split expired")
    return left


def debit(home, v, method, offset, count):
    with j.locked(home / "mutex"):
        check(j.get(home / "budget") == v, "changed admission")
        remaining(v)
        check(
            (method, offset, count)
            in [("grpo", 0, 1), ("m1", 1, 1), ("m1-f", 2, 2), (ARM, 4, 1), (ARM, 5, 1)],
            "slot identity",
        )
        check(
            all(
                (home / f"slot-{i}").exists()
                and j.get(home / f"slot-{i}")
                == dict(id=v["id"], method=SLOTS[i], ordinal=i + 1)
                for i in range(offset)
            ),
            "noncontiguous consumption",
        )
        for i in range(offset, offset + count):
            j.put(
                home / f"slot-{i}", dict(id=v["id"], method=method, ordinal=i + 1), True
            )


def inactive(attempt):
    s = j.get(attempt / "status.json")
    check(
        s["status"] == "SUCCEEDED"
        and s["children_clean"]
        and s.get("ended")
        and not s.get("release_error")
        and j.file(attempt / "released.json")
        and s["token"] == attempt.name
        and s["pid"] > 1
        and not Path(f"/proc/{s['pid']}").exists(),
        "old worker live or release unverified",
    )
    with j.locked(attempt.parent.parent / "run.lock"):
        check(
            j.get(attempt.parent.parent / "current.json")["token"] == attempt.name,
            "newer attempt",
        )


def check_return(v, anchor, dest, receipt):
    from .continuity import audit_import

    remaining(v)
    j.direct(dest)
    check(
        not dest.is_relative_to(Path(v["out"]))
        and not dest.is_relative_to(Path(v["root"])),
        "old or shared location",
    )
    result = audit_import(dest, j.h(receipt))
    meta = j.get(dest / "RESTORED")
    m = meta["manifest"]
    i = m["identity"]
    check(
        result["scope"] == "split"
        and result["method"] == ARM
        and i["run"] == v["id"]
        and i["commit"] == v["commit"]
        and i["fork"] is None
        and m["parent"] is None
        and m["batch"] == 1
        and m["phase"] == "paused"
        and m["attempt"] == anchor["token"]
        and result["point"] == anchor["point"]
        and meta["files"] == m["files"]
        and not meta["ancestry"]
        and digest(i) == anchor["identity"],
        "wrong parent or experiment",
    )
    proof = j.get(dest / "LAB_VERIFIED")
    check(
        digest(j.h(proof["nonce"])) == v["id"]
        and proof["point"] == anchor["point"]
        and proof["receipt"] == receipt,
        "Lab verification required",
    )
    check(
        {
            str(p.relative_to(dest))
            for p in dest.rglob("*")
            if not p.is_dir() or p.is_symlink()
        }
        == set(m["files"]) | {"RESTORED", "LAB_VERIFIED"},
        "unapproved return files",
    )
    return i


def identity(cfg, src, sid):
    from . import records, bridge

    m = dict(
        config=cfg,
        operation="train",
        server="vast",
        id=sid,
        method=ARM,
        model=cfg["model"],
        protocol=records.protocol(cfg),
        source=src,
    )
    return dict(bridge.identity(m, "vastA", "s1"), scope="split", total=2)


def close_first(attempt, export):
    from . import bridge

    inactive(attempt)
    o = j.get(attempt / "request.json")
    i = o["continuity"]["identity"]
    d, x = bridge.locations(o)
    c = j.get(d / "commit-001.json")
    check(
        i["scope"] == "split"
        and o["split"] == "first"
        and not o["formal"]
        and not (d / "bound-002.json").exists()
        and not (d / "complete.json").exists()
        and not export.exists(),
        "first boundary",
    )
    parts = bridge.members(d, x, 1)
    parts["results/verified.json"] = attempt / "verified.json"
    key = j.spool(
        export,
        parts,
        i,
        j.get(attempt / "environment.json"),
        attempt.name,
        1,
        c["updates"],
        c["version"],
        "paused",
    )
    j.verify(export, key, digest(i))
    return dict(
        point=key,
        identity=digest(i),
        token=attempt.name,
        attempt=str(attempt),
        source=str(export),
    )


def continuation_code(text):
    # Applied to the bounded derivative before the worker seal. Its training
    # body and 64-step scheduler remain byte identical.
    old = "    if commits:\n        check(1<=len(commits)<=control"
    check(
        text.count(old) == 1 and text.count("    done=0\n") == 1,
        "bounded source changed",
    )
    new = """    check(len(commits) in (1,2) and control==dict(batches=2,updates=2,generations=257),"split cursor")
    if len(commits)==2:
        check(1<=len(commits)<=control"""
    out = text.replace(old, new).replace("    done=0\n", "    done=1\n")
    compile(out, "bounded-second", "exec")
    return out


def isolate(old, allowed, cache=None):
    # Read allowlist for the second attempt only. No old output, login home
    # or pre-existing user caches. Keep GPU device nodes and system libraries.
    import ctypes as c

    lib = c.CDLL(None, use_errno=True)

    def ok(x):
        if x < 0:
            raise OSError(c.get_errno(), os.strerror(c.get_errno()))
        return x

    # REFER is denied even when not handled. Never grant it on the output,
    # restored data or system roots. The compiler uses tmp.pid_*/file -> file.
    refer = 1 << 13
    if cache is not None:
        check(ok(lib.syscall(444, 0, 0, 1)) >= 2, "cache isolation requires Landlock ABI >=2")
        check(cache.name == ".compiler" and cache.parent in allowed
              and cache.resolve(strict=True) == cache and cache.is_dir()
              and cache.stat().st_uid == os.getuid() and cache.stat().st_mode & 0o777 == 0o700
              and not any(cache.iterdir()), "fresh private compiler cache required")
    mask = 12 | (refer if cache is not None else 0)
    fd = ok(lib.syscall(444, c.byref(c.c_uint64(mask)), 8, 0))

    class Rule(c.Structure):
        _pack_ = 1
        _fields_ = [("access", c.c_uint64), ("parent", c.c_int32)]

    for p in (
        list(
            map(
                Path,
                [
                    "/usr",
                    "/etc",
                    "/proc",
                    "/sys",
                    "/dev",
                    "/opt",
                    "/run",
                    "/lib",
                    "/lib64",
                    "/bin",
                    "/sbin",
                ],
            )
        )
        + allowed + ([] if cache is None else [cache])
    ):
        if p.exists():
            check(
                not old.resolve().is_relative_to(p.resolve()) and not p.resolve().is_relative_to(old.resolve()), "overlapping old and allowed paths"
            )
            f = os.open(p, os.O_PATH)
            try:
                ok(lib.syscall(445, fd, 1, c.byref(Rule(mask if p == cache else 12, f)), 0))
            finally:
                os.close(f)
    ok(lib.prctl(38, 1, 0, 0, 0))
    ok(lib.syscall(446, fd, 0))
    os.close(fd)
    try:
        os.open(old / "plan.json", os.O_RDONLY)
    except PermissionError:
        return
    raise ValueError("old checkout is readable")
