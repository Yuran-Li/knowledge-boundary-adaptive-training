"""Append-only local mirror. Publish the head only after durable verified copies."""

import os, shutil, tempfile, fcntl
from pathlib import Path
from ..common import local, check, read, sha, digest
from .state import Journal, publish, sync


def copy(src, dst, expected):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as out, src.open(
            "rb"
        ) as inp:
            shutil.copyfileobj(inp, out)
            out.flush()
            os.fsync(out.fileno())
        check(sha(out.name) == expected, "replica copy")
        os.link(out.name, dst)
        Path(out.name).unlink()
        sync(dst.parent)
    check(sha(dst) == expected, "replica conflict")


def replicate(root, target, manifest):
    target.mkdir(parents=True, exist_ok=True)
    check(
        root.resolve() == root
        and target.resolve() == target
        and not target.is_relative_to(root)
        and not root.is_relative_to(target),
        "separate backup",
    )
    with (target / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        head = target / "index.json"
        old = read(head) if head.exists() else None
        n = manifest["generation"]
        files = {}
        if old:
            a = old["manifest"]
            check(
                old["seal"] == digest([a, old["files"]])
                and a["identity"] == manifest["identity"]
                and a["generation"] <= n
                and digest(read(root / f"step-{a['generation']:03}/commit.json"))
                == a["head"],
                "replica lineage",
            )
            files.update(old["files"])
        paths = set(manifest["objects"])
        for pattern in [
            "online/step-*/*.claim",
            "online/step-*/*.lp",
            "online/step-*/*.json",
            "online/step-*/adapter_model.safetensors",
            "reward_cache/**/*.json",
            "*.json",
        ]:
            paths.update(
                str(p.relative_to(root))
                for p in root.glob(pattern)
                if p.name != "recovery.json"
            )
        for name in sorted(paths - files.keys()):
            src = local(root, name)
            files[name] = sha(src)
            copy(src, local(target, name), files[name])
        check(
            all(local(target, name).is_file() for name in files),
            "missing backup object",
        )
        publish(
            head, dict(manifest=manifest, files=files, seal=digest([manifest, files]))
        )


def previous(target, m, files):
    """Project exactly one corrupt payload out of an otherwise authenticated chain.

    Retain all claims, online answers, LPs and scoring evidence. The missing
    transaction must replay to the original typed state before it can publish.
    """
    n = m["generation"]
    check(1 < n <= 64 and "replay" not in m, "no preceding checkpoint")
    receipt, state = f"step-{n:03}/commit.json", f"step-{n:03}/state.pt"
    path = local(target, state)
    check(
        not path.exists() or (path.is_file() and sha(path) != files[state]),
        "rollback requires a corrupt latest payload",
    )
    proof = local(target, receipt)
    rec = read(proof)
    check(
        sha(proof) == files[receipt]
        and rec["sha"] == files[state]
        and rec["identity"] == m["identity"]
        and rec["cursor"] == n
        and digest(rec) == m["head"]
        and digest(rec["evidence"]) == rec["transaction"],
        "unverified rollback receipt",
    )
    prefix = dict(
        m,
        generation=n - 1,
        head=rec["parent"],
        objects=m["objects"][:-2],
        replay=dict(head=m["head"], record=rec),
    )
    skip = {receipt, state, "model.json", "handoff.json"}
    return prefix, {k: v for k, v in files.items() if k not in skip}


def restore(target, root, *, previous_if_corrupt=False):
    check(
        not root.exists()
        and root.resolve() == root
        and target.resolve() == target
        and not root.is_relative_to(target),
        "fresh restore destination",
    )
    index = read(local(target, "index.json"))
    m, files = index["manifest"], index["files"]
    check(
        index["seal"] == digest([m, files]) and set(m["objects"]) <= files.keys(),
        "backup index",
    )
    check(
        1 <= m["generation"] <= 64
        and m["objects"]
        == [
            f"step-{i:03}/{name}"
            for i in range(1, m["generation"] + 1)
            for name in ("commit.json", "state.pt")
        ],
        "backup coverage",
    )
    if previous_if_corrupt:
        m, files = previous(target, m, files)
    root.parent.mkdir(exist_ok=True, parents=True)
    temp = Path(tempfile.mkdtemp(dir=root.parent))
    for name, value in files.items():
        copy(local(target, name), local(temp, name), value)
    publish(temp / "recovery.json", m)
    with Journal(temp, m["identity"]) as j:
        j.load(True)
        check(j.parent == m["head"] and j.n == m["generation"], "restore head")
    check(not root.exists(), "destination appeared during restore")
    os.rename(temp, root)
    sync(root.parent)
    return m
