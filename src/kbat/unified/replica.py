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


def restore(target, root):
    check(
        not root.exists()
        and root.resolve() == root
        and target.resolve() == target
        and not root.is_relative_to(target),
        "fresh restore destination",
    )
    index = read(target / "index.json")
    m, files = index["manifest"], index["files"]
    check(
        index["seal"] == digest([m, files]) and set(m["objects"]) <= files.keys(),
        "backup index",
    )
    root.parent.mkdir(exist_ok=True, parents=True)
    temp = Path(tempfile.mkdtemp(dir=root.parent))
    for name, value in files.items():
        copy(local(target, name), local(temp, name), value)
    publish(temp / "recovery.json", m)
    with Journal(temp, m["identity"]) as j:
        j.load(True)
        check(j.parent == m["head"] and j.n == m["generation"], "restore head")
    os.rename(temp, root)
    sync(root.parent)
    return m
