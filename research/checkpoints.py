"""Retention for opt-in unified runs. The CLI defaults to a read-only plan."""

import argparse, fcntl, json, os, sys, time
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import journal as j, puller, unified_archive as archive
from src.kbat.common import check, digest, local, read, sha
from src.kbat.unified import replica, retention as r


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
        and len({number(d) for d in points.values()})
        >= min(number(head), cfg.get("lab_keep_last", 2)),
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
        except (ProcessLookupError, FileNotFoundError):
            pass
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


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    for name in ("store", "backup", "config", "sign", "ack"):
        p.add_argument("--" + name, type=Path)
    p.add_argument("--apply", metavar="EXPECTED_HEAD")
    print(json.dumps(manage(**vars(p.parse_args())), sort_keys=True))
