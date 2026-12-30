"""Append-only local mirror. Publish the head only after durable verified copies."""

import os, shutil, tempfile, fcntl, re
from pathlib import Path
from . import retention, epochs
from ..common import local, check, read, sha, digest


def copy(src, dst, expected):
    from .state import sync

    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with tempfile.NamedTemporaryFile(
            dir=dst.parent, delete=False, prefix=".copy-"
        ) as out:
            tmp = Path(out.name)
            try:
                with src.open("rb") as inp:
                    try:
                        fcntl.ioctl(out.fileno(), 0x40049409, inp.fileno())
                    except OSError as err:
                        import errno

                        if err.errno not in (
                            errno.EOPNOTSUPP,
                            errno.ENOTTY,
                            errno.EXDEV,
                            errno.EINVAL,
                        ):
                            raise
                        shutil.copyfileobj(inp, out, 4 << 20)
                out.flush()
                os.fsync(out.fileno())
                check(sha(tmp) == expected, "replica copy")
                os.link(tmp, dst)
            finally:
                tmp.unlink(missing_ok=True)
            sync(dst.parent)
    check(sha(dst) == expected, "replica conflict")


def intact(folder, files):
    for name, expected in files.items():
        path = local(folder, name)
        check(path.is_file() and sha(path) == expected, "damaged object " + name)


def retained(target):
    """Read-only fallback discovery. A prefix never authorizes replay of lost work."""
    valid = []
    failures = []
    for f in sorted((target / "indexes").glob("*.json"), reverse=True):
        try:
            doc = read(local(target, "indexes/" + f.name))
            m = doc["manifest"]
            check(
                f.name == f"{m['generation']:03}-{digest(doc)}.json"
                and doc["seal"] == digest([m, doc["files"]]),
                "historical index",
            )
            if (target / ".retired" / digest(doc)).exists():
                continue
            intact(target, doc["files"])
            valid.append((m["generation"], len(doc["files"]), digest(doc)))
        except (OSError, ValueError, KeyError, TypeError) as e:
            failures.append([f.name, type(e).__name__])
    return dict(latest=max(valid, default=None), rejected=failures, run=False)


def publication(instance, generation):
    if instance is None and generation is None:
        return None
    check(
        all(
            isinstance(x, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", x)
            for x in (instance, generation)
        ),
        "supply both instance and generation",
    )
    return dict(instance=instance, generation=generation)


def local_volume(path):
    """Only host filesystems may participate in the synchronous commit path."""
    check(path.is_absolute() and ".." not in path.parts, "absolute local path")
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        mount = Path(
            re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), left.split()[4])
        )
        if path.is_relative_to(mount):
            mounts.append((len(mount.parts), right.split()[0]))
    check(
        mounts
        and max(mounts)[1]
        in {"ext4", "xfs", "btrfs", "overlay", "zfs", "ext3", "f2fs", "bcachefs"},
        "local persistent volume required; network mounts belong on the pull side",
    )
    check(path.resolve() == path, "indirect local path")


def transferable(name):
    return bool(
        re.fullmatch(
            r"step-\d{3,}/(?:commit\.json|state\.pt)|(?:binding|model|handoff|(?:bound|score|graded(?:-4k)?|auto(?:-4k)?|effective)-\d{3,})\.json"
            r"|online/step-\d{3,}/(?:model\.json|adapter_config\.json|adapter_model\.safetensors|[0-9a-f]{64}\.(?:json|claim|lp))"
            r"|validation-\d{3,}\.json|recovery-gap-[0-9a-f]{64}\.json|diagnostics-\d{3,}\.(?:json|npy)|(?:prefix|evaluation/cache)/[0-9a-f]{64}\.json|reward_cache/(?:epoch-\d{3,}/)?[0-9a-f]{64}\.json|evaluation/(?:rows|report|manifest)\.json",
            name,
        )
    )


def published_paths(root, objects, scope):
    paths = set(objects)
    for pattern in [
        "online/step-*/*.claim",
        "online/step-*/*.lp",
        "online/step-*/*.json",
        "online/step-*/adapter_model.safetensors",
        "reward_cache/**/*.json",
        "prefix/*.json",
        "diagnostics-*.npy",
        "evaluation/cache/*.json",
        "*.json",
    ]:
        paths.update(
            str(p.relative_to(root))
            for p in root.glob(pattern)
            if p.name != "recovery.json"
            and (not scope or transferable(str(p.relative_to(root))))
        )
    return paths


def replicate(root, target, manifest, *, scope=None, final=False):
    from .state import publish, sync

    local_volume(target)
    local_volume(root)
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
        check(
            manifest["objects"] == retention.objects(manifest), "publication coverage"
        )
        files = {}
        sizes = {}
        check(not final or scope, "final publication requires scope")
        if old:
            a = old["manifest"]
            check(old.get("scope") == scope, "publication scope changed")
            if scope:
                check(
                    old["point"]
                    == digest([scope, old["seal"], old["sizes"], old["phase"]]),
                    "publication digest",
                )
                sizes.update(old["sizes"])
                if old["phase"] == "archived":
                    check(a == manifest, "archive already sealed")
                    final = True
            check(
                old["seal"] == digest([a, old["files"]])
                and a["identity"] == manifest["identity"]
                and a["generation"] <= n
                and digest(read(root / f"step-{a['generation']:03}/commit.json"))
                == a["head"],
                "replica lineage",
            )
            files.update(old["files"])
            intact(root, files)
            intact(target, files)
        paths = {
            k
            for k in published_paths(root, manifest["objects"], scope)
            if retention.keep(manifest, k)
        }
        if retention.sparse(manifest["identity"]):
            files = retention.projected(manifest, files)
            if scope:
                sizes = {h: sizes[h] for h in set(files.values())}
            # Never infer eligibility from an absent file.
            if manifest["identity"]["backend_identity"] == "unified_cuda/1":
                check(
                    all(
                        retention.weight(i) in paths
                        for i in retention.layout(manifest)["adapters"]
                    ),
                    "missing retained LoRA",
                )
        if final:
            check(
                n == epochs.total(manifest["identity"])
                and manifest["identity"]["backend_identity"] == "unified_cuda/1",
                "unfinished archive",
            )
            paths.update(
                "evaluation/" + f + ".json" for f in ("rows", "report", "manifest")
            )
        reader = retention.config(manifest["identity"]).get("sftp_reader")
        if reader:
            from research.checkpoints import reader_access

            reader_access(target, manifest["identity"], scope, ())
        for name in sorted(paths - files.keys()):
            src = local(root, name)
            files[name] = sha(src)
            copy(src, local(target, name), files[name])
            if scope:
                sizes[files[name]] = src.stat().st_size
        check(
            all(local(target, name).is_file() for name in files),
            "missing backup object",
        )
        # Never bless a changed source under a newly computed object digest.
        parent = None
        for i in range(1, n + 1):
            name = f"step-{i:03}"
            rec = read(local(root, name + "/commit.json"))
            check(
                rec["identity"] == manifest["identity"]
                and rec["cursor"] == i
                and (
                    not retention.keep(manifest, name + "/state.pt")
                    or rec["sha"] == files[name + "/state.pt"]
                )
                and rec["parent"] == parent
                and rec["transaction"] == digest(rec["evidence"]),
                "source transaction drift",
            )
            parent = digest(rec)
        check(parent == manifest["head"], "source head drift")
        doc = dict(manifest=manifest, files=files, seal=digest([manifest, files]))
        if scope:
            phase = (
                "archived"
                if final
                else (
                    "trained"
                    if "handoff.json" in files
                    and manifest["identity"]["backend_identity"] == "unified_cuda/1"
                    else "batch"
                )
            )
            doc.update(
                scope=scope,
                sizes=sizes,
                phase=phase,
                point=digest([scope, doc["seal"], sizes, phase]),
            )
            if final:
                check(
                    all(
                        sha(local(target, k)) == h == sha(local(root, k))
                        for k, h in files.items()
                    ),
                    "final local archive drift",
                )
        if old and retention.sparse(manifest["identity"]):
            check(retention.extends(old, doc), "retention continuity")
        if old != doc:
            indexes = target / "indexes"
            indexes.mkdir(exist_ok=True)
            if old:
                publish(
                    indexes / f"{old['manifest']['generation']:03}-{digest(old)}.json",
                    old,
                )
            for directory in {local(target, name).parent for name in paths}:
                sync(directory)
            for directory in ("online", "evaluation"):
                if (target / directory).exists():
                    sync(target / directory)
            publish(head, doc)
        if reader:
            reader_access(target, manifest["identity"], scope, [*files, "index.json"])
        return doc


def previous(target, m, files):
    """Project exactly one corrupt payload out of an otherwise authenticated chain.

    Retain all claims, online answers, LPs and scoring evidence. The missing
    transaction must replay to the original typed state before it can publish.
    """
    n = m["generation"]
    check(
        1 < n <= epochs.total(m["identity"]) and "replay" not in m,
        "no preceding checkpoint",
    )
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


def restore(target, root, *, previous_if_corrupt=False, point=None):
    # Pin the mirror until the reader has a fully materialized private copy.
    from contextlib import nullcontext

    lock = local(target, ".lock")
    with lock.open("rb") if lock.exists() else nullcontext() as fd:
        if fd:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return _restore(
            target, root, previous_if_corrupt=previous_if_corrupt, point=point
        )


def _restore(target, root, *, previous_if_corrupt=False, point=None):
    if point is not None:
        check(
            not previous_if_corrupt and re.fullmatch("[a-f0-9]{64}", point),
            "exact retained index required",
        )
        (path,) = local(target, "indexes").glob("*-" + point + ".json")
        index = read(local(target, "indexes/" + path.name))
        check(not local(target, ".retired/" + point).exists(), "retired point")
        check(
            digest(index) == point
            and path.name == f"{index['manifest']['generation']:03}-{point}.json",
            "wrong retained point",
        )
    else:
        index = read(local(target, "index.json"))
    return install(target, root, index, previous_if_corrupt=previous_if_corrupt)


def install(target, root, index, *, objects=False, previous_if_corrupt=False):
    from .state import Journal, publish, sync

    check(
        not root.exists()
        and root.resolve() == root
        and target.resolve() == target
        and not root.is_relative_to(target),
        "fresh restore destination",
    )
    m, files = index["manifest"], index["files"]
    if m["identity"]["backend_identity"] == "unified_cuda/1":
        check(
            index.get("scope")
            and all(transferable(k) for k in files)
            and index["point"]
            == digest([index["scope"], index["seal"], index["sizes"], index["phase"]]),
            "device restore scope",
        )
    check(
        index["seal"] == digest([m, files]) and set(m["objects"]) <= files.keys(),
        "backup index",
    )
    check(
        1 <= m["generation"] <= epochs.total(m["identity"])
        and m["objects"] == retention.objects(m)
        and files == retention.projected(m, files),
        "backup coverage",
    )
    if previous_if_corrupt:
        check(
            not retention.sparse(m["identity"]),
            "select an independent retained --point",
        )
        m, files = previous(target, m, files)
    root.parent.mkdir(exist_ok=True, parents=True)
    check(
        not target.is_relative_to(root)
        and shutil.disk_usage(root.parent).free
        > sum(
            local(target, "objects/" + h if objects else k).stat().st_size
            for k, h in files.items()
        )
        + (128 << 20),
        "restore capacity or overlap",
    )
    temp = Path(tempfile.mkdtemp(dir=root.parent, prefix=".restore-"))
    try:
        for name, value in files.items():
            src = local(target, "objects/" + value if objects else name)
            copy(src, local(temp, name), value)
        publish(temp / "recovery.json", m)
        with Journal(temp, m["identity"]) as j:
            j.load(True)
            check(j.parent == m["head"] and j.n == m["generation"], "restore head")
        check(not root.exists(), "destination appeared during restore")
        if objects:
            # Only the Lab restore path runs independent verification of the current pointer.
            receipt = read(local(target, "VERIFIED"))
            if receipt["point"] != index["point"] and retention.sparse(m["identity"]):
                # Historical restore is isolated. Never manufacture a current receipt.
                receipt = read(local(target, "verified-points/" + index["point"]))
                check(
                    not local(target, ".retired/" + index["point"]).exists(),
                    "retired Lab point",
                )
                publish(temp / ".historical", dict(point=index["point"]))
            check(
                not previous_if_corrupt
                and receipt["point"] == index["point"]
                and receipt["batch"] == m["generation"]
                and read(local(target, "indexes/" + index["point"])) == index,
                "current Lab receipt required",
            )
            if not (temp / ".historical").exists():
                publish(temp / ".lab-point", dict(index=index, verified=receipt))
        if objects or m["identity"]["backend_identity"] == "unified_cuda/1":
            publish(
                temp / ".restored",
                dict(
                    point=index.get("point"), scope=index.get("scope"), head=m["head"]
                ),
            )
        for path, _, _ in os.walk(temp, topdown=False):
            sync(Path(path))
        os.rename(temp, root)
    finally:
        if temp.exists():
            shutil.rmtree(temp)
    sync(root.parent)
    return m
