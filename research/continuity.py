"""Verified recovery commands. No implicit training, remote writes or cloud API."""

import argparse, os, json, time, sys, tempfile, shutil, fcntl, contextlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research import journal as j, puller, bridge
from src.kbat.common import check, digest


def locate(d, expected, key=None, local=False):
    if not local:
        return puller.select(d, key, expected)
    head = j.pointer(d, "HEAD")
    check(head and (not key or key in j.chain(d, head)), "unknown local head")
    k = key or head
    failed = []
    while k:
        try:
            m, files = j.verify(d, k, expected)
            return k, m, files, failed
        except Exception as e:
            if key:
                raise
            failed.append(dict(point=k, reason=str(e)[:200]))
            k = j.loadpoint(d, k)["parent"]
    raise ValueError("no complete local point " + str(failed[:2]))


def materialize(d, expected, dest, key=None, local=False):
    k, m, files, failed = locate(d, expected, key, local)
    check(not m["inflight"], "unresolved slots " + str(m["inflight"][:12]))
    check(key or not failed, "review fallback first, then specify --point " + k)
    dest = j.direct(dest)
    check(
        not dest.exists() and not dest.is_relative_to(d),
        "new nonoverlapping destination required",
    )
    size = sum(v[1] for v in files.values())
    j.mkdir(dest.parent)
    check(shutil.disk_usage(dest.parent).free > size + (128 << 20), "recovery storage")
    with j.locked(dest.parent / ("." + dest.name + ".install.lock")):
        check(not dest.exists(), "target exists")
        tmp = Path(tempfile.mkdtemp(dir=dest.parent))
        for rel, (a, n) in files.items():
            p = tmp / j.pathkey(rel)
            j.mkdir(p.parent)
            with j.file(j.obj(d, a)).open("rb") as r, p.open("xb") as w:
                shutil.copyfileobj(r, w, 1 << 20)
                w.flush()
                os.fsync(w.fileno())
            check(p.stat().st_size == n and j.sha(p) == a, "copy changed")
        ancestry = {
            r: v
            for key in j.chain(d, k)
            for r, v in j.loadpoint(d, key)["files"].items()
            if not j.needed(m["identity"], r, m["batch"])
        }
        j.put(
            tmp / "RESTORED",
            dict(point=k, manifest=m, files=files, ancestry=ancestry),
            True,
        )
        for dirpath, dirs, _ in os.walk(tmp, topdown=False):
            j.fs(Path(dirpath))
        tmp.rename(dest)
        j.fs(dest.parent)
    return dict(
        point=k,
        receipt=j.sha(dest / "RESTORED"),
        bytes=size,
        fallback=failed,
        run=False,
    )


def probe(job):
    j.direct(job)
    o = j.get(job / "launch.json")
    f = job / "runs" / j.name(o["name"])
    a = f / "attempts" / j.name(j.get(f / "current.json")["token"])
    req = j.get(a / "request.json")
    check(req["name"] == o["name"] and req["token"] == a.name, "attempt mismatch")
    s = j.get(a / "status.json") if (a / "status.json").is_file() else {}
    lock = j.file(f / "run.lock")
    with lock.open("rb") as fd:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held = False
        except BlockingIOError:
            held = True
    d, _ = bridge.locations(o)
    pid = s.get("pid")
    alive = bool(type(pid) == int and pid > 1 and Path(f"/proc/{pid}").exists())
    clean = not held and not alive and bool(s.get("ended") and s.get("children_clean"))
    n = len(list(d.glob("commit-???.json")))
    return dict(
        run=o["name"],
        attempt=a.name,
        lock=held,
        process_present=alive,
        heartbeat=s.get("heartbeat"),
        status=s.get("status"),
        batches=n,
        inflight=bridge.unresolved(d, n),
        decision=(
            "MONITOR_ONLY"
            if held or alive
            else "INACTIVE" if clean else "UNKNOWN_BLOCKED"
        ),
        path=str(a),
    )


def permit(a):
    p = j.direct(a.restore)
    check(j.sha(p / "RESTORED") == j.h(a.receipt), "trusted receipt required")
    audit_import(p, a.receipt)
    r = j.get(p / "RESTORED")
    i = r["manifest"]["identity"]
    check(
        i["scope"] == "formal" and a.generation != i["generation"] and a.instance,
        "new formal generation required",
    )
    check(not r["manifest"]["inflight"], "unresolved slots")
    if a.job:
        check(probe(a.job)["decision"] != "MONITOR_ONLY", "original process running")
    check(
        a.fence and a.reason and len(a.reason) >= 12,
        "explicit fencing or fork declaration required",
    )
    if a.fence == "local":
        check(a.job, "old job required")
        v = probe(a.job)
        check(
            v["run"] == i["run"]
            and v["decision"] == "INACTIVE"
            and not v["inflight"]
            and v["batches"] == r["manifest"]["batch"],
            "live, unknown, newer or inflight work",
        )
    check(
        a.fence != "fork" or a.accept_duplicate_risk,
        "fork requires --accept-duplicate-risk",
    )
    doc = dict(
        parent=r["point"],
        receipt=a.receipt,
        instance=j.name(a.instance),
        generation=j.name(a.generation),
        fence=a.fence,
        reason=a.reason,
        prior=str(a.job) if a.job else None,
        platform_review=a.platform_review,
        authorized_at=time.time(),
    )
    if a.write:
        j.put(p / "TAKEOVER", doc, True)
    return dict(authorization=doc, saved=a.write, run=False)


def audit_import(root, receipt):
    root = j.direct(root)
    check(j.sha(root / "RESTORED") == j.h(receipt), "untrusted receipt")
    data = j.get(root / "RESTORED")
    m = j.validate(data["manifest"])
    check(digest(j.encode(m)) == data["point"] and not m["inflight"], "invalid point")
    total = 0
    for k, (a, n) in data["files"].items():
        f = j.file(root / j.pathkey(k))
        total += n
        check(
            total <= j.LIMIT and f.stat().st_size == n and j.sha(f) == j.h(a),
            "recovery object changed " + k,
        )
    return dict(
        point=data["point"],
        bytes=total,
        method=m["identity"]["method"],
        scope=m["identity"]["scope"],
        run=False,
    )


def send(a):
    check(
        a.config and a.restore and a.dest and a.receipt,
        "write config, restore, receipt and dest required",
    )
    c = j.get(j.file(a.config))
    check(
        a.config.stat().st_uid == os.getuid() and not a.config.stat().st_mode & 0o077,
        "private config required",
    )
    check(
        c["mode"] == "sftp"
        and c["role"] == "restore-only"
        and c["source"] == str(a.dest),
        "explicit restore-only identity and destination",
    )
    puller.ssh(c)
    result = audit_import(a.restore, a.receipt)
    check(result["scope"] in ("formal", "split"), "fixtures cannot be sent")
    root = puller.quoted(a.dest)
    check(root != "/" and root == str(a.dest), "explicit destination")
    if a.write:
        incoming = root + ".incoming-" + result["point"][:16]
        files = j.get(a.restore / "RESTORED")["files"]
        dirs = sorted({str(p) for k in files for p in Path(k).parents if str(p) != "."})
        cmds = ["mkdir " + incoming] + ["mkdir " + incoming + "/" + d for d in dirs]
        for k in [
            *files,
            "RESTORED",
            *(["LAB_VERIFIED"] if result["scope"] == "split" else []),
        ]:
            cmds.append(
                "put -f " + puller.quoted(a.restore / k) + " " + incoming + "/" + k
            )
        # Unique destination only. No remote shell, no sync-delete and no credential transfer.
        puller.sftp(c, cmds, j.MAX)
        result["uploaded_to"] = incoming
    return result


def same_instance(a):
    """No transport, no probes on other hosts, no authorization or start."""
    state = probe(a.job)
    check(
        state["decision"] == "INACTIVE" and not state["inflight"],
        "live, ambiguous or in-flight job",
    )
    opts = j.get(a.job / "launch.json")
    t = opts["continuity"]
    root = j.direct(t["export"])
    point = j.pointer(root, "HEAD")
    check(
        point
        and point == j.h(a.point)
        and t["identity_sha"] == j.h(a.identity)
        and t["identity"]["run"] == state["run"],
        "pin this run, identity and local head",
    )
    tip = j.loadpoint(root, point)
    check(
        tip["identity"] == t["identity"]
        and tip["batch"] == state["batches"]
        and not tip["inflight"],
        "unresolved or newer native work",
    )
    data, _ = bridge.locations(opts)
    n = state["batches"]
    commit = j.get(data / f"commit-{n:03}.json")
    check(
        commit["step"] == n
        and commit["file"] == f"state-{n:03}.pt"
        and j.sha(data / commit["file"]) == commit["sha"]
        and commit["version"] == tip["version"],
        "damaged or divergent native head",
    )
    for ancestor in reversed(j.chain(root, point)):
        refs = j.loadpoint(root, ancestor)["files"]
        k = f"train/commit-{n:03}.json"
        if k in refs:
            check(
                j.sha(data / f"commit-{n:03}.json") == refs[k][0],
                "native receipt differs from export",
            )
            break
    else:
        raise ValueError("missing native receipt")
    if a.write:
        check(
            a.dest and not j.direct(a.dest).is_relative_to(a.job),
            "fresh restore destination required",
        )
        result = materialize(root, a.identity, a.dest, point, True)
        m = j.get(a.dest / "RESTORED")["manifest"]
    else:
        _, m, _, _ = locate(root, a.identity, point, True)
        result = dict(point=point, run=False)
    check(
        m["identity"] == t["identity"]
        and m["batch"] == state["batches"]
        and not m["inflight"]
        and probe(a.job) == state
        and j.pointer(root, "HEAD") == point,
        "attempt or local head changed",
    )
    return dict(result, batches=m["batch"], next="permit --fence local", network=False)


def seed(previous, current):
    """Preseed only independently verified bytes. Never copy identity or progress."""
    old, src = puller.settings(previous)
    new, dst = puller.settings(current)
    check(
        old["run"] == new["run"]
        and old["generation"] != new["generation"]
        and src != dst
        and not dst.is_relative_to(src)
        and not src.is_relative_to(dst),
        "different generation of same run required",
    )
    key = j.pointer(src)
    check(key, "no verified source")
    if old.get("format") == "unified-v1":
        from research import unified_archive

        objects = unified_archive.verify(old, src, key)["sizes"]
    else:
        _, files = j.verify(src, key, old["identity"])
        objects = {h: n for h, n in files.values()}
    j.mkdir(dst)
    check(
        dst.stat().st_uid == os.getuid() and not dst.stat().st_mode & 0o077,
        "private vault",
    )
    with j.locked(dst / "daemon.lock"), j.locked(dst / "pull.lock"):
        check(
            not j.pointer(dst) and not (dst / "status").exists(),
            "seed only before startup",
        )
        out = j.mkdir(dst / "objects")
        copied = 0
        for h, size in objects.items():
            target = j.obj(dst, h)
            if not target.exists():
                check(
                    shutil.disk_usage(out).free > size + (128 << 20),
                    "insufficient seed space",
                )
                with tempfile.NamedTemporaryFile(dir=out, delete=False) as f, j.file(
                    j.obj(src, h)
                ).open("rb") as stream:
                    shutil.copyfileobj(stream, f, 4 << 20)
                    f.flush()
                    os.fsync(f.fileno())
                check(j.sha(Path(f.name)) == h, "seed digest")
                os.rename(f.name, target)
                copied += size
            else:
                check(j.sha(target) == h, "seed conflict")
        j.fs(out)
    return dict(
        source=key, objects=len(objects), copied=copied, verified=False, run=False
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = "challenge certify readiness finalize seed same-instance test once start daemon pause unpause stop flush status verify list gc plan restore permit probe check-import send seal watch legacy install-isd install-tail"
    p.add_argument("action", choices=commands.split())
    for opt in "config archive dest restore job attempt".split():
        p.add_argument("--" + opt, type=Path)
    p.add_argument("--from-config", type=Path)
    for opt in "identity point receipt instance generation reason".split():
        p.add_argument("--" + opt)
    p.add_argument("--fence", choices=["local", "retired", "fork"])
    for opt in "local write accept-duplicate-risk platform-review".split():
        p.add_argument("--" + opt, action="store_true")
    a = p.parse_args()
    op = a.action
    if op == "readiness":
        from research import runtime_backup

        return runtime_backup.observe(j.direct(a.config))
    if op == "finalize":
        status = puller.service(j.direct(a.config), "flush")
        check(status["terminal"] == "LAB_VERIFIED", "ARCHIVE_PENDING")
        return status
    if op == "seed":
        check(
            a.write and a.config and a.from_config,
            "explicit --write and two private configs required",
        )
        return seed(a.from_config, a.config)
    if op == "same-instance":
        return same_instance(a)
    if op in ("challenge", "certify"):
        from research import split

        check(a.write and a.dest, "explicit --write --dest required")
        if op == "challenge":
            return split.challenge(a.dest)
        c, d = puller.settings(j.direct(a.config))
        check(
            c["mode"] == "sftp" and a.restore,
            "Lab SFTP vault and challenge path required",
        )
        return split.certify(c, d, a.dest, j.direct(a.restore), a.point)
    if op in "test once start daemon pause unpause stop flush status".split():
        return puller.service(j.direct(a.config), op)
    if op == "send":
        return send(a)
    if op == "check-import":
        return audit_import(a.restore, a.receipt)
    if op == "probe":
        return probe(a.job)
    if op in ("install-isd", "install-tail"):
        check(
            a.attempt.name == os.environ.get("KBAT_STAGE0C_JOB"), "requires supervisor"
        )
        o = j.get(a.attempt / "request.json")
        check(
            o["token"] == a.attempt.name
            and (
                (o["formal"] and o["action"] == "formal")
                or (
                    o.get("split") == "second"
                    and not o["formal"]
                    and o["action"] == "smoke"
                    and o["continuity"]["identity"]["scope"] == "split"
                    and o["method"] == "isdpo-kbat"
                )
            ),
            "unauthorized",
        )
        d, x = bridge.locations(o)
        if op == "install-tail":
            return bridge.install_tail(o, d)
        return bridge.stage(d, x, o, j.get(x / (j.ARM + ".json")))
    if op == "watch":
        check(
            a.attempt.name == os.environ.get("KBAT_STAGE0C_JOB"),
            "supervised worker only",
        )
        return bridge.watch(a.attempt)
    if op == "seal":
        v = probe(a.job)
        check(v["decision"] == "INACTIVE", "must confirm stopped")
        return bridge.seal(Path(v["path"]), True) if a.write else v
    if op == "permit":
        return permit(a)
    if op == "legacy":
        p = j.direct(a.archive)
        entries = sorted(p.glob("commit-???.json"))
        return dict(
            status=(
                "NATIVE_VALIDATOR_REQUIRED"
                if entries
                else (
                    "ADAPTER_ONLY"
                    if (p / "adapter_model.safetensors").exists()
                    else "BLOCKED"
                )
            ),
            commits=len(entries),
            portable=False,
            reason="No verified sidecars; never fabricate optimizer/EMA/RNG",
        )
    if a.config:
        c, d = puller.settings(j.direct(a.config))
        if c.get("format") == "unified-v1":
            from research import unified_archive

            return unified_archive.recover(c, d, a)
        a.identity = c["identity"]
        check(not a.local, "wrong source")
    else:
        d = j.direct(a.archive)
    j.h(a.identity)
    if op == "restore" and a.write:
        return materialize(d, a.identity, a.dest, a.point, a.local)
    if op in ("list", "gc"):
        ref = "HEAD" if a.local else "VERIFIED"
        points = j.chain(d, j.pointer(d, ref))
        rows = []
        used = set()
        for k in points:
            m = j.loadpoint(d, k)
            check(digest(m["identity"]) == a.identity, "identity mismatch")
            rows.append([k, m["batch"], m["updates"], m["phase"]])
            used.update(v[0] for v in m["files"].values())
        if op == "gc":
            return dict(
                dry_run=True,
                delete=False,
                retained=len(used),
                unreferenced_review_only=[
                    f.name for f in (d / "objects").iterdir() if f.name not in used
                ],
            )
        return rows
    k, m, files, fallback = locate(d, a.identity, a.point, a.local)
    n = m["batch"]
    i = m["identity"]
    done = n == i["total"]
    details = {}
    if op == "verify" and a.config and "log/streams-0.txt" in files:
        from research.training_logs import verify_local
        details["training_archive"] = verify_local(c, d, k)
    return dict(
        **details,
        point=k,
        review_fallback=bool(fallback),
        verified=True,
        identity=i,
        phase=m["phase"],
        batches=n,
        updates=m["updates"],
        next_batch=None if done else n + 1,
        next_prompt_ordinal=None if done else 16 * n + 1,
        redo_after=n,
        sync=(
            "rebind and ACK four rollout ranks"
            if not done
            else "handoff/evaluation only"
        ),
        inflight=m["inflight"],
        fallback=fallback,
        run=False,
    )


if __name__ == "__main__":
    try:
        print(json.dumps(main(), ensure_ascii=False, indent=2))
    except Exception as e:
        print("BLOCKED", type(e).__name__, str(e)[:480], file=sys.stderr)
        sys.exit(3)
