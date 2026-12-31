"""Retention for opt-in unified runs. The CLI defaults to a read-only plan."""

import argparse, fcntl, json, os, sys, time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import journal as j, puller, unified_archive as archive
from src.kbat.common import check, digest, local, read, sha
from src.kbat.unified import replica, retention as r, epochs


def number(doc):
    return doc["manifest"]["generation"]


def protected(docs, count):
    steps = set(sorted({number(d) for d in docs.values()})[-count:])
    return {k: d for k, d in docs.items() if number(d) in steps}


def lab_history(c, d, head):
    check(j.pointer(d) == head["point"], "stale Lab pointer")
    docs = {}
    for f in j.direct(d / "indexes").iterdir():
        key = j.h(f.name)
        doc = archive.index(c, d, key)
        check(r.extends(doc, head), "Lab fork or unfinished publication")
        check(
            j.get(d / "verified-points" / key)
            == dict(point=key, batch=number(doc), identity=c["identity"]),
            "unverified point",
        )
        docs[key] = doc
    check(head["point"] in docs, "missing verified history")
    return docs


def lab_points(c, d, head):
    cfg = r.config(head["manifest"]["identity"])
    check(cfg["policy"] != "full", "legacy archive requires current VERIFIED")
    return protected(lab_history(c, d, head), cfg.get("lab_keep_last", 2))


def context(doc):
    ident = doc["manifest"]["identity"]
    return dict(
        **doc["scope"], run=ident["run_id"], identity=digest([doc["scope"], ident])
    )


def history(target, head):
    c = context(head)
    docs = {digest(head): archive.validate(c, head)}
    for f in j.direct(target / "indexes").glob("*.json"):
        doc = archive.validate(c, read(j.file(f)))
        k = digest(doc)
        check(
            f.name == f"{number(doc):03}-{k}.json" and r.extends(doc, head),
            "foreign index or fork",
        )
        docs[k] = doc
    return docs


def validate_local(root, target, doc):
    """Validate each retained logical set without materializing any extra copy."""
    m = doc["manifest"]
    for base in (target, root):
        replica.intact(base, doc["files"])
    parent = None
    for n in range(1, number(doc) + 1):
        rec = read(j.file(target / f"step-{n:03}/commit.json"))
        check(
            rec["identity"] == m["identity"]
            and rec["cursor"] == n
            and rec["parent"] == parent
            and digest(rec["evidence"]) == rec["transaction"]
            and rec["version"] == rec["evidence"]["after"],
            "transaction divergence",
        )
        if r.keep(m, r.state(n)):
            check(doc["files"][r.state(n)] == rec["sha"], "checkpoint digest")
            archive.checkpoint(target / r.state(n), rec)
        if m["identity"]["backend_identity"] == "unified_cuda/1" and r.keep(
            m, r.weight(n)
        ):
            check(
                rec["evidence"]["adapter"] == doc["files"][r.weight(n)], "adapter drift"
            )
        parent = digest(rec)
    check(parent == m["head"], "invalid recovery head")


def make_ack(path, head, points):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    cfg = r.config(head["manifest"]["identity"])
    check(
        cfg.get("lab_public_key")
        and (
            cfg["policy"] == "full"
            or len({number(d) for d in points.values()})
            >= min(number(head), cfg.get("lab_keep_last", 2))
        ),
        "insufficient independent Lab points or no key",
    )

    p = j.file(path)
    check(
        p.stat().st_uid == os.getuid() and not p.stat().st_mode & 0o077,
        "private signing key required",
    )
    key = Ed25519PrivateKey.from_private_bytes(j.raw(p, 32))
    body = dict(
        identity=context(head)["identity"],
        point=head["point"],
        verified=sorted(points),
        issued=int(time.time()),
    )
    ack = dict(body=body, signature=key.sign(j.encode(body)).hex())
    check_ack(ack, head)
    return ack


def check_ack(ack, head):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    cfg = r.config(head["manifest"]["identity"])
    body = ack["body"]
    key = Ed25519PublicKey.from_public_bytes(bytes.fromhex(cfg["lab_public_key"]))
    key.verify(bytes.fromhex(ack["signature"]), j.encode(body))
    check(
        body["identity"] == context(head)["identity"]
        and body["point"] == head["point"]
        and head["point"] in body["verified"]
        and 0 <= time.time() - body["issued"] <= 1800,
        "stale Lab verification",
    )


def busy(paths):
    # Supplement protocol locks with Linux descriptor and mmap checks.
    restricted = False
    for p in Path("/proc").glob("[0-9]*"):
        try:
            if p.stat().st_uid != os.getuid():
                continue
            for fd in (p / "fd").iterdir():
                try:
                    if os.readlink(fd) in paths:
                        return True
                except FileNotFoundError:
                    pass
            with (p / "maps").open(errors="replace") as f:
                for line in f:
                    if line.rstrip().split(maxsplit=5)[-1] in paths:
                        return True
        except PermissionError:
            restricted = True
        except (ProcessLookupError, FileNotFoundError):
            pass
    if restricted:
        # Some hosts hide login/session descriptors even from the same uid.
        # Require kernel exclusion on each candidate instead of assuming it is idle.
        # Unsupported filesystems, readers and mappings all fail closed.
        import signal

        for path in paths:
            with j.file(path).open("r+b") as f:
                fcntl.fcntl(f, fcntl.F_SETSIG, signal.SIGURG)
                fcntl.fcntl(f, fcntl.F_SETLEASE, fcntl.F_WRLCK)
                try:
                    if fcntl.fcntl(f, fcntl.F_GETLEASE) != fcntl.F_WRLCK:
                        return True
                finally:
                    fcntl.fcntl(f, fcntl.F_SETLEASE, fcntl.F_UNLCK)
    return False


def stamp(p):
    s = j.file(p).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def retire(base, rows, points, docs, head, apply, again):
    live = {v for d in points.values() for v in d["files"].values()}
    old = docs.keys() - points.keys()
    for k in points:
        check(not local(base, ".retired/" + k).exists(), "missing recovery window")
    candidates = {}
    for key in old:
        doc = docs[key]
        for name, h in doc["files"].items():
            if not r.tensor(name) or h in live:
                continue
            for folder in rows:
                p = local(folder, name if len(rows) == 2 else "objects/" + h)
                if not p.exists():
                    check(
                        local(base, ".retired/" + key).exists(),
                        "unexplained missing historical object",
                    )
                    continue
                if p not in candidates:
                    before = stamp(p)
                    check(sha(p) == h and before == stamp(p), "candidate changed")
                    candidates[p] = (before, h)
                check(candidates[p][1] == h, "ambiguous reference")
    check(
        not candidates or not busy({str(p) for p in candidates}),
        "open tensor or mapping",
    )
    result = dict(
        point=head["point"],
        batch=number(head),
        protected={k: number(v) for k, v in points.items()},
        retire=sorted(old),
        candidates={str(p): h for p, (_, h) in candidates.items()},
        logical_bytes=sum(t[0][2] for t in candidates.values()),
        removed=0,
    )
    if apply:
        check(apply == head["point"], "HEAD changed since preview")
        again()
        # Retire reachability before the first unlink. A crash can only leave extra bytes.
        for k in sorted(old):
            marker = local(base, ".retired/" + k)
            if not marker.exists():
                j.put(marker, dict(index=k, successor=apply), True)
        for p, (s, h) in candidates.items():
            check(stamp(p) == s, "candidate raced")
            p.unlink()
            j.fs(p.parent)
            result["removed"] += 1
    return result


def manage(
    run,
    *,
    store=None,
    backup=None,
    config=None,
    ack=None,
    sign=None,
    apply=None,
    _journal=None,
):
    j.name(run)
    with ExitStack() as locks:

        def lock(p):
            f = locks.enter_context(j.file(p).open("rb"))
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

        if config:
            check(not (store or backup or ack), "mixed storage scopes")
            c, base = puller.settings(j.direct(config))
            check(c.get("format") == "unified-v1" and c["run"] == run, "wrong vault")
            lock(base / "pull.lock")

            def again():
                check(
                    j.pointer(base) == head["point"]
                    and not any(j.direct(base / "partial").iterdir()),
                    "transfer pending",
                )
                s = j.get(base / "status")
                check(
                    not s.get("last_error")
                    and s["verified_head"] == s["head"] == head["point"],
                    "Lab behind",
                )

            head = archive.index(c, base, j.pointer(base))
            rows = [base]
        else:
            check(
                store and backup and not sign, "select Lab config or store and backup"
            )
            root, base = map(j.direct, (store, backup))
            check(
                not root.is_relative_to(base) and not base.is_relative_to(root),
                "overlapping roots",
            )
            if _journal is None:
                lock(root / ".launch")
                lock(root / ".lock")
            else:
                check(
                    _journal.root == root
                    and not _journal.lock.closed
                    and os.path.sameopenfile(
                        _journal.lock.fileno(),
                        locks.enter_context(j.file(root / ".lock").open("rb")).fileno(),
                    ),
                    "journal lock mismatch",
                )
                fcntl.flock(_journal.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock(base / ".lock")
            head = read(j.file(base / "index.json"))

            def again():
                check(
                    read(j.file(base / "index.json")) == head
                    and read(j.file(root / "recovery.json")) == head["manifest"]
                    and read(j.file(root / ".publication"))
                    == dict(target=str(base), scope=head["scope"])
                    and not any(root.glob(".pending-*"))
                    and len(list(root.glob("step-*"))) == number(head),
                    "unstable publication",
                )

            rows = [root, base]
        ident = head["manifest"]["identity"]
        check(ident["run_id"] == run, "wrong run")
        cfg = r.config(ident)
        if cfg["policy"] == "full":
            check(not apply and not sign, "full forbids eviction")
            return dict(reason="full history protected", batch=number(head), removed=0)
        again()
        if config:
            docs = lab_history(c, base, head)
            points = protected(docs, cfg.get("lab_keep_last", 2))
            for key in points:
                archive.verify(c, base, key)
            if sign:
                check(not apply, "separate signing from retirement")
                return make_ack(sign, head, points)
        else:
            docs = history(base, head)
            check(not any(base.rglob(".copy-*")), "incomplete mirror copy")
            points = protected(docs, cfg.get("keep_last", 2))
            if not cfg.get("local_only"):
                if not ack:
                    check(not apply, "Lab proof required")
                    return dict(
                        point=head["point"],
                        batch=number(head),
                        protected=sorted(points),
                        removed=0,
                        reason="Lab proof required",
                    )
                proof = j.get(ack)
                if _journal is None:
                    check_ack(proof, head)
                else:
                    # A pull can finish while the next batch is running. The receipt
                    # only covers its exact immutable prefix, never the unsent suffix.
                    key = j.h(proof["body"]["point"])
                    verified = next(
                        (v for v in docs.values() if v["point"] == key), None
                    )
                    check(verified is not None, "Lab point outside this publication")
                    check_ack(proof, verified)
                    points.update(
                        {k: v for k, v in docs.items() if number(v) >= number(verified)}
                    )
            if _journal is not None:
                check(
                    cfg.get("collect_on_commit")
                    and _journal.ident == ident
                    and _journal.parent == head["manifest"]["head"],
                    "not an authorized commit boundary",
                )
                if all(
                    k in points or local(base, ".retired/" + k).exists() for k in docs
                ):
                    return dict(removed=0, reason="nothing newly eligible")
            if docs.keys() - points.keys():
                check(
                    len({number(doc) for doc in points.values()})
                    >= min(number(head), cfg.get("keep_last", 2)),
                    "insufficient independent checkpoints",
                )
            for doc in points.values():
                validate_local(root, base, doc)
            # A previous generation is never a source of eviction authority.
            check(
                all(d["scope"] == head["scope"] for d in points.values()),
                "mixed publication",
            )
        return retire(base, rows, points, docs, head, apply, again)


def after_commit(log, target, point):
    """Caller still owns the journal and has already settled its publication ledger."""
    import warnings

    try:
        cfg = r.config(log.ident)
        check(cfg.get("collect_on_commit"), "collection not enabled")
        ack = None if cfg.get("local_only") else local(log.root, ".lab-retention-ack")
        if ack and not ack.exists():
            return dict(removed=0, reason="waiting for Lab proof")
        result = manage(
            log.ident["run_id"],
            store=log.root,
            backup=target,
            ack=ack,
            apply=point,
            _journal=log,
        )
        return {
            k: v
            for k, v in result.items()
            if k not in ("candidates", "retire", "protected")
        }
    except Exception as exc:
        # Retaining extra files must not pause training on backup lag.
        warnings.warn(
            "retention deferred: " + type(exc).__name__ + " " + str(exc)[:140]
        )
        return dict(reason="deferred", error=type(exc).__name__)


def reader_access(target, ident, scope, files):
    """Expose only published files in the dedicated chroot. No write ACL, no default inheritance."""
    import pwd, struct, stat
    from .training_logs import allowed

    check(scope and r.config(ident).get("sftp_reader") == "kbatpull", "reader scope")
    run = j.name(ident["run_id"])
    generation = j.name(scope["generation"])
    check(
        j.direct(target) == Path("/workspace/kbat-pull") / run / generation,
        "reader requires dedicated chroot path",
    )
    uid = pwd.getpwnam("kbatpull").pw_uid
    check(os.getuid() == 0 and uid > 0, "dedicated jailed account required")
    paths = dict.fromkeys([target.parent, target])
    for name in files:
        check(
            name == "index.json" or replica.transferable(name) or allowed(name),
            "not public to reader",
        )
        p = j.file(local(target, name))
        paths.update(
            dict.fromkeys(x for x in reversed(p.parents) if target in x.parents)
        )
        paths[p] = None
    for p in paths:
        s = j.direct(p).stat()
        check(s.st_uid == 0 and not s.st_mode & 0o022, "unsafe mirror ownership")
        bits = 5 if stat.S_ISDIR(s.st_mode) else 4
        acl = [
            (1, (s.st_mode >> 6) & 7, 0xFFFFFFFF),
            (2, bits, uid),
            (4, 0, 0xFFFFFFFF),
            (16, bits, 0xFFFFFFFF),
            (32, 0, 0xFFFFFFFF),
        ]
        encoded = struct.pack("<I", 2) + b"".join(
            struct.pack("<HHI", *row) for row in acl
        )
        try:
            if (
                os.getxattr(p, "system.posix_acl_access", follow_symlinks=False)
                == encoded
            ):
                continue
        except OSError as exc:
            import errno

            if exc.errno != errno.ENODATA:
                raise
        os.setxattr(
            p,
            "system.posix_acl_access",
            encoded,
            follow_symlinks=False,
        )


def reply_command(c):
    """The command and endpoint come exclusively from the private Lab configuration."""
    import re

    a = c["receipt"]
    check(
        c["mode"] == "sftp"
        and c["format"] == "unified-v1"
        and set(a)
        == {"target", "sign", "python", "code", "store", "backup", "collect_lab"}
        and type(a["collect_lab"]) is bool,
        "reply configuration",
    )
    check(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]*", a["target"]), "SSH alias")
    for name in ("python", "code", "store", "backup"):
        puller.quoted(a[name])
    check(
        c["source"] == f'/{c["run"]}/{c["generation"]}'
        and a["backup"] == "/workspace/kbat-pull" + c["source"],
        "reply path binding",
    )
    secret = j.file(a["sign"])
    check(
        secret != Path(c["key"])
        and secret.stat().st_size == 32
        and secret.stat().st_uid == os.getuid()
        and not secret.stat().st_mode & 0o077,
        "private independent 32-byte signing key required",
    )
    return [
        "/usr/bin/ssh",
        "-T",
        "-oBatchMode=yes",
        "-oIdentitiesOnly=yes",
        "-oIdentityAgent=none",
        "-oForwardAgent=no",
        "-oStrictHostKeyChecking=yes",
        "-oControlPath=none",
        "-oClearAllForwardings=yes",
        "-oUpdateHostKeys=no",
        "-oGlobalKnownHostsFile=/dev/null",
        "-oUserKnownHostsFile=" + c["known_hosts"],
        "-oConnectTimeout=15",
        "-oHostName=" + c["host"],
        "-p",
        str(c["port"]),
        a["target"],
        f'cd {a["code"]} && CUDA_VISIBLE_DEVICES= {a["python"]} -IB research/checkpoints.py --receive --run {j.name(c["run"])} --store {a["store"]} --backup {a["backup"]}',
    ]


def deliver(c, d, s):
    """Called with pull.lock held. A missed delivery is retried even if VERIFIED did not change."""
    key = j.pointer(d)
    if s.get("receipt_head") == key:
        return
    check(
        key == s["verified_head"]
        and not s["remaining"]
        and not any((d / "partial").iterdir()),
        "unfinished pull",
    )
    head = archive.index(c, d, key)
    cfg = r.config(head["manifest"]["identity"])
    sparse = cfg["policy"] != "full"
    docs = lab_history(c, d, head) if sparse else {key: head}
    points = protected(docs, cfg.get("lab_keep_last", 2))
    if sparse and len({number(v) for v in points.values()}) < min(
        number(head), cfg.get("lab_keep_last", 2)
    ):
        s["receipt_pending"] = "waiting for two independent points"
        j.put(d / "status", s)
        return
    for k in points:
        archive.verify(c, d, k)
    a = c["receipt"]
    proof = make_ack(a["sign"], head, points)
    raw = puller.exchange(
        reply_command(c),
        j.encode(proof),
        900,
        "signed receipt rejected or transport unavailable",
        response=True,
    )
    result = j.parse(raw)
    check(
        result["point"] == key and result["ack"] == digest(proof), "unconfirmed receipt"
    )
    j.put(d / "receipts" / key, dict(proof=proof, result=result))
    check(
        head["phase"] != "archived" or result["action"] != "queued",
        "waiting for terminal writer release",
    )

    def current():
        check(
            j.pointer(d) == key == s["head"] and not any((d / "partial").iterdir()),
            "Lab advanced or pending",
        )

    if sparse and a["collect_lab"] and key == s["head"]:
        check(cfg.get("collect_on_commit"), "run did not opt in")
        current()
        result["lab_removed"] = retire(d, [d], points, docs, head, key, current)[
            "removed"
        ]
    s.update(receipt_head=key, receipt=result, receipt_pending=None)
    j.put(d / "status", s)


def receive(run, store, backup, proof):
    """Verify and atomically enqueue an immutable prefix. Never compete with a trainer."""
    root, target = map(j.direct, (store, backup))
    check(
        j.get(root / ".publication")
        == dict(target=str(target), scope=read(j.file(target / "index.json"))["scope"]),
        "foreign mirror",
    )
    with j.locked(root / ".receipt.lock"):
        head = read(j.file(target / "index.json"))
        ident = head["manifest"]["identity"]
        check(
            ident["run_id"] == run
            and read(j.file(root / "recovery.json"))["identity"] == ident,
            "foreign run",
        )
        cfg = r.config(ident)
        docs = {v["point"]: v for v in history(target, head).values()}
        key = j.h(proof["body"]["point"])
        check(key in docs, "unknown checkpoint")
        doc = docs[key]
        check_ack(proof, doc)
        signed = proof["body"]["verified"]
        check(
            signed == sorted(set(signed))
            and all(k in docs and r.extends(docs[k], doc) for k in signed),
            "unknown verified point",
        )
        if cfg["policy"] != "full":
            check(
                len({number(docs[k]) for k in signed})
                >= min(number(doc), cfg.get("lab_keep_last", 2)),
                "incomplete proof",
            )
        path = root / ".lab-retention-ack"
        if path.exists():
            old = j.get(path)["body"]
            check(
                old["identity"] == proof["body"]["identity"]
                and old["issued"] <= proof["body"]["issued"]
                and r.extends(docs[old["point"]], doc)
                and (docs[old["point"]]["phase"] != "archived" or old["point"] == key),
                "receipt rollback",
            )
        j.put(path, proof)
        result = dict(
            ack=digest(proof),
            point=key,
            batch=number(doc),
            removed=0,
            action="recorded",
        )
        if cfg.get("collect_on_commit") and key == head["point"]:
            try:
                stat = manage(run, store=root, backup=target, ack=path, apply=key)
                result.update(removed=stat["removed"], action="collected")
            except BlockingIOError:
                result["action"] = "queued"
        return result


def prepare_rolling(
    folder, run, reader, target, instance, generation, plan_args, *, milestone=False
):
    """Create a private Lab configuration for a fresh deployment. No transport or daemon."""
    import subprocess
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from src.kbat.common import ROOT

    folder = j.direct(folder)
    for name in (run, instance, generation):
        j.name(name)
    reader = j.file(reader)
    check(
        reader.stat().st_uid == os.getuid() and not reader.stat().st_mode & 0o077,
        "private reader config",
    )
    data = j.get(reader)
    c = {k: data[k] for k in ("mode", "user", "host", "port", "key", "known_hosts")}
    check(
        c["user"] == "kbatpull"
        and c["mode"] == "sftp"
        and not folder.is_relative_to(ROOT),
        "private Lab directory and jailed reader required",
    )
    folder.mkdir(parents=True, mode=0o700, exist_ok=False)
    private = Ed25519PrivateKey.generate()
    key = folder / "sign"
    with os.fdopen(
        os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as f:
        f.write(private.private_bytes_raw())
        f.flush()
        os.fsync(f.fileno())
    policy = folder / "policy.json"
    cfg = r.policy(
        dict(
            policy="milestone" if milestone else "rolling",
            **(dict(every=epochs.BATCHES, weights_only=True) if milestone else {}),
            keep_last=2,
            lab_keep_last=2,
            lab_public_key=private.public_key().public_bytes_raw().hex(),
            collect_on_commit=True,
            sftp_reader=c["user"],
        )
    )
    j.put(policy, cfg, True)
    data = j.parse(
        subprocess.check_output(
            [
                sys.executable,
                "-IB",
                str(ROOT / "scripts/candidate.py"),
                "plan",
                *plan_args,
                "--platform",
                "vast",
                "--run",
                run,
                "--instance",
                instance,
                "--generation",
                generation,
                "--checkpoint-config",
                str(policy),
            ],
            env=os.environ
            | {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void"},
        )
    )
    check(isinstance(data, list) and len(data) == 1, "one method required")
    plan = data[0]
    ident = plan["identity"]
    scope = dict(instance=instance, generation=generation)
    check(
        ident["run_id"] == run
        and r.config(ident) == cfg
        and plan["publication_identity"] == digest([scope, ident]),
        "plan mismatch",
    )
    from research.layout import VAST, paths

    source = f"/{run}/{generation}"
    receipt = dict(
        target=target,
        sign=str(key),
        code=str(VAST / "releases/code" / ident["source"]),
        python=str(VAST / "runtime/env/bin/python"),
        store=str(paths(VAST, run, generation)["store"]),
        backup="/workspace/kbat-pull" + source,
        collect_lab=True,
    )
    c.update(
        scope,
        format="unified-v1",
        identity=plan["publication_identity"],
        run=run,
        source=source,
        vault=str(folder / "vault"),
        receipt=receipt,
    )
    config = folder / "pull.json"
    j.put(config, c, True)
    _, vault = puller.settings(config)
    j.put(folder / "plan.json", plan, True)
    return dict(
        config=str(config),
        policy=str(policy),
        vault=str(vault),
        commit=ident["source"],
        identity=c["identity"],
        started=False,
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    for name in ("store", "backup", "config", "sign", "ack"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--apply", metavar="EXPECTED_HEAD")
    p.add_argument(
        "--receive", action="store_true", help="receive a signed Lab proof on stdin"
    )
    prepare = p.add_mutually_exclusive_group()
    prepare.add_argument(
        "--prepare-rolling", type=Path, metavar="PRIVATE_LAB_DIRECTORY"
    )
    prepare.add_argument(
        "--prepare-milestone",
        type=Path,
        metavar="PRIVATE_LAB_DIRECTORY",
        help="retain an independent Student at each epoch boundary",
    )
    p.add_argument("--reader", type=Path)
    p.add_argument("--target")
    p.add_argument("--instance")
    p.add_argument("--generation")
    p.add_argument("--plan-args", nargs=argparse.REMAINDER)
    args = vars(p.parse_args())
    milestone = args.pop("prepare_milestone")
    folder = args.pop("prepare_rolling") or milestone
    setup = {
        k: args.pop(k)
        for k in ("reader", "target", "instance", "generation", "plan_args")
    }
    if folder:
        check(
            all(setup.values()) and not any(v for k, v in args.items() if k != "run"),
            "provide reader, target, labels and plan arguments only",
        )
        print(
            json.dumps(
                prepare_rolling(folder, args["run"], **setup, milestone=bool(milestone))
            )
        )
        sys.exit(0)
    check(
        all(v is None for v in setup.values()),
        "setup flags require --prepare-rolling or --prepare-milestone",
    )
    if args.pop("receive"):
        check(
            not any(args[k] for k in ("apply", "sign", "ack", "config")),
            "receive options",
        )
        response = receive(
            args["run"],
            args["store"],
            args["backup"],
            j.parse(sys.stdin.buffer.read(65537)),
        )
    else:
        response = manage(**args)
    print(json.dumps(response, sort_keys=True))
