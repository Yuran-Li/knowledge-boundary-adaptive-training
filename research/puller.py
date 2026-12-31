"""Lab puller. Read-only SFTP for content. Optional signed reply over a separate SSH identity."""

from . import journal as j
from pathlib import Path
import os, time, sys, subprocess as sp, tempfile, re, shutil, signal, contextlib, hashlib
from src.kbat.common import check, digest


def settings(p):
    p = j.file(p)
    check(
        p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o077 == 0,
        "config must be private",
    )
    c = j.get(p)
    j.h(c["identity"])
    check(
        c.get("format", "native") in ("native", "unified-v1"), "unknown backup format"
    )
    for k in ["run", "instance", "generation"]:
        j.name(c[k])
    d = j.direct(c["vault"]) / c["run"] / c["instance"] / c["generation"]
    check(not p.is_relative_to(d), "config inside archive")
    if c["mode"] == "local":
        source = j.direct(c["source"])
        check(not source.is_relative_to(d) and not d.is_relative_to(source), "overlap")
    else:
        check(c["mode"] == "sftp", "transport")
        ssh(c)
    if "receipt" in c:
        from .checkpoints import reply_command

        reply_command(c)
    return c, d


def ssh(c):
    for k in ["key", "known_hosts"]:
        f = j.file(c[k])
        check(
            f.stat().st_uid == os.getuid()
            and not f.stat().st_mode & 0o077
            and re.fullmatch(r"/[A-Za-z0-9_./-]+", str(f)),
            "private identity/host file",
        )
    check(
        re.fullmatch("[A-Za-z0-9][A-Za-z0-9.-]*", c["host"])
        and re.fullmatch("[A-Za-z_][A-Za-z0-9_-]*", c["user"])
        and 1 <= c["port"] <= 65535,
        "remote identity",
    )
    check(
        re.fullmatch(r"/[A-Za-z0-9._/-]+", c["source"]) and ".." not in c["source"],
        "remote path",
    )
    return [
        "/usr/bin/sftp",
        "-q",
        "-F",
        "/dev/null",
        "-b",
        "-",
        "-P",
        str(c["port"]),
        "-i",
        c["key"],
        "-oBatchMode=yes",
        "-oIdentitiesOnly=yes",
        "-oIdentityAgent=none",
        "-oForwardAgent=no",
        "-oStrictHostKeyChecking=yes",
        "-oUpdateHostKeys=no",
        "-oGlobalKnownHostsFile=/dev/null",
        "-oUserKnownHostsFile=" + c["known_hosts"],
        "-oConnectTimeout=15",
        "-oServerAliveInterval=20",
        "-oServerAliveCountMax=3",
        c["user"] + "@" + c["host"],
    ]


def sftp(c, commands, limit):
    cmd = [
        "/usr/bin/prlimit",
        "--fsize=" + str(limit) + ":" + str(limit),
        "--",
        *ssh(c),
    ]
    exchange(
        cmd,
        ("\n".join(commands) + "\n").encode(),
        1800,
        "SFTP failure, check pinned host/auth/path or retry",
    )


def exchange(cmd, payload, seconds, failure, *, response=False):
    j.boundary()
    proc = sp.Popen(
        cmd,
        stdin=sp.PIPE,
        stdout=sp.PIPE if response else sp.DEVNULL,
        stderr=sp.DEVNULL,
        start_new_session=True,
        env={"PATH": "/usr/bin:/bin", "LANG": "C"},
    )
    try:
        end = time.monotonic() + seconds
        while True:
            j.boundary()
            try:
                out, _ = proc.communicate(payload, timeout=0.5)
                break
            except sp.TimeoutExpired:
                if time.monotonic() >= end:
                    raise
                payload = None
    except BaseException:
        if proc.poll() is None:
            # This private session owns only the SFTP client and its SSH child.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
        proc.wait()
        raise
    check(proc.returncode == 0, failure)
    return out


def quoted(p):
    check(
        re.fullmatch(r"/[A-Za-z0-9_./-]+", str(p)) and ".." not in str(p),
        "unsafe SFTP argument",
    )
    return str(p)


def receive(c, pairs, limit):
    if c["mode"] == "sftp":
        cmds = []
        for key, p in pairs:
            if p.exists():
                j.file(p)
            cmds.append("get -af " + quoted(Path(c["source"]) / key) + " " + quoted(p))
        sftp(c, cmds, limit)
    else:
        for key, p in pairs:
            src = j.file(Path(c["source"]) / key)
            check(src.stat().st_size <= limit, "oversize")
            off = j.file(p).stat().st_size if p.exists() else 0
            with src.open("rb") as f, p.open("ab") as g:
                f.seek(off)
                while chunk := f.read(1 << 20):
                    g.write(chunk)
                    j.boundary()
                g.flush()
                os.fsync(g.fileno())


def meta(c, d, key):
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        p = Path(tmp) / "value"
        limit = (
            64 << 20
            if key == "index.json" and c.get("format") == "unified-v1"
            else j.META
        )
        receive(c, [(key, p)], limit)
        return j.raw(p, limit)


def observe(c, d):
    head = j.h(j.parse(meta(c, d, "HEAD"))["point"])
    b = meta(c, d, "points/" + head + "/manifest.json")
    check(digest(b) == head, "unstable head")
    m = j.validate(j.parse(b))
    check(
        digest(m["identity"]) == c["identity"]
        and all(m["identity"][k] == c[k] for k in ("instance", "generation", "run")),
        "source identity changed",
    )
    return head, m


def status(d, c=None, *, checked=None):
    s = j.get(d / "status") if (d / "status").exists() else {}
    now = time.time()
    a = []
    key = j.pointer(d)
    unified = c and c.get("format") == "unified-v1"
    if c:
        check(s.get("identity", c["identity"]) == c["identity"], "vault identity")
    if unified:
        from . import unified_archive as archive

        m = archive.summary(c, d, key) if key else None
    else:
        m = j.loadpoint(d, key) if key else None
    n = m["batch"] if m else 0
    gap = s.get("observed", 0) - n
    if gap > 4:
        a.append("LAG_OVER_4")
    if m and m["phase"] == "archived" and key != checked:
        try:
            if unified:
                archive.verify(c, d, key, deep=False)
            else:
                j.verify(d, key, s["identity"], deep=False)
        except Exception:
            a.append("ARCHIVE_DAMAGED")
    heart = j.get(d / "daemon.json") if (d / "daemon.json").exists() else {}
    closed = (
        key
        and heart.get("state") == "STOPPED"
        and heart.get("reason") == "ARCHIVED"
        and heart.get("point") == key
    )
    if s.get("last_error") or (not closed and now - s.get("observed_at", 0) > 180):
        a.append("OFFLINE_OR_STALE")
    if (
        s.get("head") != key
        and now - s.get("last_success", s.get("first_seen", 0)) > 1800
    ):
        a.append("NEW_UNVERIFIED_30M")
    if c and "receipt" in c and key and s.get("receipt_head") != key:
        a.append("RECEIPT_PENDING")
    if s.get("training_logs"):
        record = d / "training-logs" / "progress.json"
        report = j.get(record) if record.exists() else {}
        ready = (
            key
            and report.get("point") == key
            and report.get("state") == "TRAINING_VERIFIED"
        )
        s["training_archive"] = "TRAINING_VERIFIED" if ready else "PENDING"
        s["log_sync"] = report
        if report.get("error") or (
            m and m["phase"] in ("trained", "archived") and not ready
        ):
            a.append("TRAINING_LOGS_PENDING")
        if report.get("view_error"):
            a.append("NAVIGATION_CONFLICT")
    if heart:
        if now - heart["at"] > 150 and heart["state"] != "STOPPED":
            a.append("STALE_DAEMON")
        s["daemon"] = heart
    if d.exists() and shutil.disk_usage(d).free < 30 << 30:
        a.append("LOW_SPACE")
    return dict(
        s,
        verified=n,
        gap=gap,
        alerts=a,
        point=key,
        terminal=(
            "LAB_VERIFIED"
            if m
            and m["phase"] == "archived"
            and key == s.get("head") == s.get("verified_head")
            and not a
            else "ARCHIVE_PENDING"
        ),
    )


def due(s, m, key, now):
    if s.get("verified_head") == key:
        return False
    return (
        not s.get("verified_head")
        or m["phase"] in ("trained", "archived", "paused", "exit")
        or m["batch"] - s.get("batch", 0) >= 4
        or now - s.get("last_success", 0) >= 1800
    )


def rebuild(d, state, key, size):
    """Recover the exact PEFT bytes locally or require the original object by SFTP."""
    import torch, zipfile
    from safetensors.torch import save_file

    f = j.file(j.obj(d, state))
    with zipfile.ZipFile(f) as z:
        check(
            len(z.infolist()) < 10000
            and sum(e.file_size for e in z.infolist()) <= j.MAX
            and all(e.compress_type == 0 for e in z.infolist()),
            "unsupported state archive",
        )
    weights = torch.load(f, map_location="cpu", weights_only=True, mmap=True)["adapter"]
    with tempfile.TemporaryDirectory(dir=d / "partial") as t:
        p = Path(t) / "rebuilt"
        for meta in ({"format": "pt"}, None):
            save_file(weights, str(p), metadata=meta)
            if p.stat().st_size == size and j.sha(p) == key:
                with p.open("rb") as r:
                    os.fsync(r.fileno())
                p.rename(j.obj(d, key))
                j.fs(d / "objects")
                return True
    return False


def transfer(c, d, s, t, wanted, kinds, rebuilds, known, sources=None):
    """Shared resumable receiver. Only validated complete objects become visible."""
    todo = []
    j.mkdir(d / "objects")
    j.mkdir(d / "partial")
    for a, size in wanted.items():
        j.boundary()
        o = j.obj(d, a)
        if o.exists():
            check(
                j.file(o).stat().st_size == size and (a in known or j.sha(o) == a),
                "corrupt existing object",
            )
            s["skipped"] += size
            continue
        p = d / "partial" / a
        off = j.file(p).stat().st_size if p.exists() else 0
        check(off <= size, "oversized partial")
        s["reused_partial"] += off
        s["remaining"] += size - off
        todo.append((a, p, off, size))
    check(
        shutil.disk_usage(d).free > s["remaining"] + (128 << 20),
        "insufficient vault space",
    )
    normal = [r for r in todo if r[0] not in rebuilds or r[2]]
    delayed = [r for r in todo if r[0] in rebuilds and not r[2]]
    for seq in (normal, delayed):
        for start in range(0, len(seq), 64):
            group = []
            for item in seq[start : start + 64]:
                a, p, off, size = item
                if seq is delayed and rebuild(d, rebuilds[a], a, size):
                    s["rebuilt_bytes"] += size
                    s["remaining"] -= size
                else:
                    group.append(item)
            try:
                items = [
                    (sources[a] if sources is not None else "objects/" + a, p)
                    for a, p, off, size in group
                    if off < size or not p.exists()
                ]
                if items:
                    receive(c, items, max(size for a, p, off, size in group))
            finally:
                for a, p, off, size in group:
                    if p.exists():
                        amt = j.file(p).stat().st_size - off
                        s["payload"] += amt
                        s[kinds[a]] += amt
                        s["remaining"] -= amt
                s["rate"] = round(s["payload"] / max(time.time() - t, 0.001), 1)
                s["eta"] = round(s["remaining"] / s["rate"], 1) if s["rate"] else None
                j.put(d / "status", s)
            for a, p, off, size in group:
                check(j.file(p).stat().st_size == size, "incomplete transfer")
                if j.sha(p) != a:
                    p.rename(p.with_suffix(".bad-" + str(time.time_ns())))
                    raise ValueError("payload checksum " + a)
                with p.open("rb") as f:
                    os.fsync(f.fileno())
                p.rename(j.obj(d, a))
            j.fs(d / "objects")


def pull(c, d, force=False, probe=False):
    try:
        result = _pull(c, d, force, probe)
    except Exception:
        # A failure before the first commit can still leave diagnostic logs.
        # Keep the original error and never manufacture a recovery receipt.
        if not probe and not j.pointer(d):
            from . import training_logs
            with contextlib.suppress(Exception), j.locked(d / "log-sync.lock"):
                training_logs.receive(c, d)
        raise
    if probe or not result.get("training_logs") or not result.get("point"):
        return result
    from . import training_logs

    with j.locked(d / "log-sync.lock"):
        key = j.pointer(d)
        try:
            report = training_logs.sync(c, d, key)
        except Exception as exc:
            report = dict(
                state="PENDING", at=time.time(), point=key, error=str(exc)[:240]
            )
        j.put(d / "training-logs" / "progress.json", report)
        return status(
            d, c, checked=key if "ARCHIVE_DAMAGED" not in result["alerts"] else None
        )


def _pull(c, d, force=False, probe=False):
    with j.locked(d / "pull.lock"):
        t = time.time()
        s = j.get(d / "status") if (d / "status").exists() else {"first_seen": t}
        check(
            s.get("identity", c["identity"]) == c["identity"],
            "different identity at vault",
        )
        s.update(
            identity=c["identity"],
            payload=0,
            science_bytes=0,
            tensor_bytes=0,
            rebuilt_bytes=0,
            skipped=0,
            remaining=0,
            reused_partial=0,
            rate=0,
            eta=None,
        )
        try:
            if c.get("format") == "unified-v1":
                from . import unified_archive

                result = unified_archive.pull(c, d, s, t, force, probe)
                if not probe and "receipt" in c and j.pointer(d):
                    check(
                        "ARCHIVE_DAMAGED" not in result["alerts"],
                        "Lab archive integrity failure",
                    )
                    from .checkpoints import deliver

                    deliver(c, d, s)
                    return status(d, c, checked=s.get("receipt_head"))
                return result
            key, m = observe(c, d)
            s.update(
                observed_at=time.time(),
                observed=m["batch"],
                training_logs=s.get("training_logs", False)
                or "log/streams-0.txt" in m["files"],
                head=key,
                phase=m["phase"],
                last_error=None,
            )
            j.put(d / "status", s)
            if probe or (not force and key == s.get("verified_head")):
                return status(d)
            # Archive immutable scientific observations every poll. Only a due
            # recovery point may request optimizer tensors or move VERIFIED.
            promote = force or due(s, m, key, t)

            prior = j.pointer(d)
            if prior == key:
                if force:
                    j.verify(d, key, c["identity"])
                    if m["phase"] == "archived":
                        check(observe(c, d)[0] == key, "terminal head changed")
                        s["observed_at"] = time.time()
                s.update(
                    last_success=time.time(),
                    batch=m["batch"],
                    verified_head=key,
                    retries=0,
                )
                j.put(d / "status", s)
                return status(d)
            pending = []
            k = key
            wanted = {}
            kinds = {}
            rebuilds = {}
            science_head = s.get("science_head")
            passed = not science_head or science_head == prior
            while k != prior:
                check(k and len(pending) < 1024, "missing parent or foreign fork")
                if k == science_head:
                    passed = True
                if (d / "points" / k / "COMPLETE").is_file():
                    v = j.loadpoint(d, k)
                    b = j.encode(v)
                else:
                    b = meta(c, d, "points/" + k + "/manifest.json")
                check(
                    digest(b) == k
                    and (
                        (d / "points" / k / "COMPLETE").is_file()
                        or meta(c, d, "points/" + k + "/COMPLETE") == j.encode(k)
                    ),
                    "incomplete source",
                )
                v = j.validate(j.parse(b))
                check(digest(v["identity"]) == c["identity"], "parent identity")
                pending.append((k, v))
                n = v["batch"]
                st = v["files"].get(f"train/state-{n:03}.pt")
                sync = v["files"].get(
                    f"train/online/step-{n+1:03}/adapter_model.safetensors"
                )
                if (
                    st
                    and sync
                    and promote
                    and j.needed(m["identity"], f"train/state-{n:03}.pt", m["batch"])
                ):
                    rebuilds[sync[0]] = st[0]
                for rel, (a, size) in v["files"].items():
                    j.boundary()
                    tensor = j.is_tensor(rel)
                    if tensor and (
                        not promote or not j.needed(m["identity"], rel, m["batch"])
                    ):
                        continue
                    kinds[a] = "tensor_bytes" if tensor else "science_bytes"
                    check(wanted.setdefault(a, size) == size, "inconsistent size")
                check(
                    len(wanted) <= 200000 and sum(wanted.values()) <= j.LIMIT,
                    "excessive inputs",
                )
                k = v["parent"]
            check(passed, "scientific archive fork")
            known = set()
            if prior:
                # Only reuse material previously verified in this vault. Check storage stamps.
                bound = j.loadpoint(d, prior)["batch"]
                for parent in j.chain(d, prior):
                    for rel, (a, size) in j.loadpoint(d, parent)["files"].items():
                        if not j.needed(m["identity"], rel, bound):
                            continue
                        o = j.file(j.obj(d, a))
                        st = o.stat()
                        check(st.st_size == size, "lost parent object")
                        if a not in known and st.st_ctime > s.get("last_success", 0):
                            check(j.sha(o) == a, "changed parent")
                        known.add(a)
            transfer(c, d, s, t, wanted, kinds, rebuilds, known)
            for k, v in reversed(pending):
                check(j.publish(d, v, "STAGED") == k, "manifest mismatch")
            s.update(science_head=key, last_log=time.time())
            if not promote:
                j.put(d / "status", s)
                return status(d)
            j.verify(d, key, c["identity"], known=known)
            if m["phase"] == "archived":
                # A closing acknowledgement always includes a fresh full read.
                j.verify(d, key, c["identity"], deep=False)
                check(observe(c, d)[0] == key, "terminal head changed")
                s["observed_at"] = time.time()
            check(
                meta(c, d, "points/" + key + "/manifest.json") == j.encode(m),
                "remote revision changed",
            )
            for k, v in reversed(pending):
                j.put(d / "verified-parents" / k, dict(parent=v["parent"]))
            j.boundary()
            j.put(d / "snapshots" / key, dict(point=key, batch=m["batch"], prior=prior))
            j.put(d / "VERIFIED", dict(point=key, batch=m["batch"], at=time.time()))
            s.update(
                last_success=time.time(),
                last_log=time.time(),
                batch=m["batch"],
                verified_head=key,
                retries=0,
            )
            j.put(d / "status", s)
            return status(d, checked=key)
        except Exception as e:
            s.update(
                last_error=str(e)[:280],
                retries=s.get("retries", 0) + 1,
                failed_bytes=s.get("failed_bytes", 0) + s["payload"],
            )
            j.put(d / "status", s)
            raise


def select(d, key=None, expected=None):
    k = j.pointer(d)
    failed = []
    initial = None
    check(k, "no VERIFIED pointer")
    while k:
        try:
            m = j.loadpoint(d, k)
            if initial is None:
                initial = m["batch"]
            if (key is None or k == key) and (
                not (d / "snapshots").exists() or (d / "snapshots" / k).exists()
            ):
                m, files = j.verify(d, k, expected)
                return k, m, files, failed
        except Exception as e:
            if key:
                raise
            failed.append({"point": k, "reason": str(e)[:200]})
        # A damaged manifest cannot supply its own parent. Use the independent local ledger.
        try:
            k = j.loadpoint(d, k)["parent"]
        except Exception:
            k = j.get(d / "verified-parents" / k)["parent"]
    raise ValueError("no verified ancestor " + str(failed[:3]))


def sealed(c, d, result):
    # Only a verified terminal export for this exact generation can retire its reader.
    if not result or result.get("terminal") != "LAB_VERIFIED":
        return None
    with j.locked(d / "pull.lock"):
        key = j.pointer(d)
        s = j.get(d / "status")
        if not (
            key
            and key == result["point"] == s["head"] == s["verified_head"]
            and s["identity"] == c["identity"]
            and ("receipt" not in c or s.get("receipt_head") == key)
            and s["phase"] == "archived"
            and s["batch"] == s["observed"]
            and (c.get("format") == "unified-v1" or s["batch"] == 64)
            and not s.get("last_error")
            and not s["remaining"]
            and not any((d / "partial").iterdir())
            and j.get(d / "control") == "unpause"
        ):
            return None
        if c.get("format") == "unified-v1":
            from . import unified_archive as archive

            doc = archive.validate(c, j.parse(meta(c, d, "index.json")), key)
            check(
                doc["phase"] == "archived"
                and doc["manifest"]["generation"] == s["batch"]
                and doc == archive.index(c, d, key),
                "unstable terminal publication",
            )
        else:
            if s.get("science_head") != key or j.pointer(d, "STAGED") != key:
                return None
            point, m = observe(c, d)
            if m["identity"]["scope"] != "formal":
                return None
            check(
                point == key
                and m["phase"] == "archived"
                and not m["inflight"]
                and m == j.loadpoint(d, key)
                and meta(c, d, "points/" + key + "/COMPLETE") == j.encode(key),
                "terminal head changed",
            )
        return key if j.get(d / "control") == "unpause" else None


def service(config, op):
    c, d = settings(config)
    if op == "status" and not d.exists():
        return dict(terminal="ARCHIVE_PENDING", alerts=["NEVER_STARTED"])
    j.mkdir(d)
    check(
        d.stat().st_uid == os.getuid() and d.stat().st_mode & 0o077 == 0,
        "vault must be private",
    )
    if op == "status":
        return status(d, c)
    if op in ("once", "flush", "test"):
        return pull(c, d, op != "test", op == "test")
    if op in ("pause", "stop", "unpause"):
        j.put(d / "control", op)
        return op
    if op == "start":
        with j.locked(d / "launch.lock"):
            with j.locked(d / "daemon.lock"):
                pass
            j.put(d / "control", "unpause")
            with (d / "daemon.log").open("ab") as log:
                p = sp.Popen(
                    [
                        sys.executable,
                        "-IB",
                        str(Path(__file__).with_name("continuity.py")),
                        "daemon",
                        "--config",
                        str(config),
                    ],
                    start_new_session=True,
                    stdin=sp.DEVNULL,
                    stdout=log,
                    stderr=log,
                    close_fds=True,
                )
            for _ in range(100):
                if p.poll() is not None and p.returncode:
                    raise ValueError("daemon startup failed")
                if (d / "daemon.json").exists() and j.get(d / "daemon.json")[
                    "pid"
                ] == p.pid:
                    return status(d, c)
                time.sleep(0.1)
            raise ValueError("daemon startup timeout")
    check(op == "daemon", "unknown action")
    with j.locked(d / "daemon.lock"):

        def pulse(state, **details):
            j.put(
                d / "daemon.json",
                dict(at=time.time(), pid=os.getpid(), state=state, **details),
            )

        import threading

        done = threading.Event()

        def tick():
            while not done.wait(20):
                pulse("TRANSFER" if j.get(d / "control") != "pause" else "PAUSED")

        heartbeat = threading.Thread(target=tick, daemon=True)
        heartbeat.start()
        interval = 60
        deadline = 0
        delay = 5
        reason, point = "ERROR", None
        try:
            while True:
                cmd = j.get(d / "control")
                if cmd == "stop":
                    reason = "USER_STOP"
                    break
                pulse("PAUSED" if cmd == "pause" else "RUNNING")
                if cmd != "pause" and time.time() >= deadline:
                    try:
                        next_check = 0.0

                        def stopping():
                            nonlocal next_check
                            if time.monotonic() < next_check:
                                return False
                            next_check = time.monotonic() + 0.1
                            return j.parse((d / "control").read_bytes()) == "stop"

                        with j.interruptible(stopping):
                            result = pull(c, d)
                            j.boundary()
                            point = sealed(c, d, result)
                        if point:
                            reason = "ARCHIVED"
                            break
                        deadline = time.time() + interval
                        delay = 5
                    except j.StopRequested:
                        reason = "USER_STOP"
                        break
                    except Exception as exc:
                        pulse("RETRY", error=str(exc)[:240])
                        deadline = time.time() + delay
                        delay = min(300, delay * 2)
                time.sleep(0.25)
        finally:
            done.set()
            heartbeat.join()
            pulse(
                "FAILED" if reason == "ERROR" else "STOPPED", reason=reason, point=point
            )
