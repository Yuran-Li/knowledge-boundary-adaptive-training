"""Append-only training evidence, outside checkpoint identities and retention.

The existing supervisor publishes bounded immutable chunks. The Lab puller
uses its existing read-only transport and resumable object receiver.
"""

import contextlib
import hashlib
import os
import re
import sys
import time
from pathlib import Path

from . import journal as j
from src.kbat.common import check, digest

CHUNK = 4 << 20
INDEX = "training-logs/index.json"
LOG = r"(?:train\.log|telemetry/(?:events-\d+\.jsonl|nvml-[A-Za-z0-9_-]+\.jsonl?))(?:\.\d+)?"
FORMAT = "kbat.training-logs/1"


def allowed(path):
    return path == INDEX or bool(re.fullmatch("training-logs/objects/" + j.HEX, path))


def prefix(f, size):
    h = hashlib.sha256()
    while size:
        data = f.read(min(size, CHUNK))
        check(data, "log truncated during snapshot")
        size -= len(data)
        h.update(data)
        j.boundary()
    return h


def capture(folder, paths, previous):
    """Follow inode through rename. Copy-truncate starts a new immutable stream."""
    rows = dict(previous)
    added = set()
    for name, path in sorted(paths.items(), reverse=True):
        check(re.fullmatch(LOG, name), "unexpected log path")
        with j.file(path).open("rb") as f:
            st = os.fstat(f.fileno())
            token = digest([st.st_dev, st.st_ino])
            old = next(
                (v for v in reversed(list(rows.values())) if v["file"] == token), None
            )
            if old and old["size"] <= st.st_size:
                h = prefix(f, old["size"])
                if h.hexdigest() != old["sha"]:
                    old = None
            else:
                old = None
            if not old:
                f.seek(0)
                h = hashlib.sha256()
                key = name if name not in rows else f"rotations/{len(rows)}/{name}"
                old = dict(file=token, name=key, size=0, chunks=[])
            chunks = list(old["chunks"])
            remaining = st.st_size - old["size"]
            while remaining:
                data = f.read(min(remaining, CHUNK))
                check(data, "log changed during read")
                remaining -= len(data)
                h.update(data)
                sha = digest(data)
                dest = j.obj(folder, sha)
                if not dest.exists():
                    from tempfile import NamedTemporaryFile

                    with NamedTemporaryFile(
                        dir=j.mkdir(dest.parent), delete=False
                    ) as out:
                        out.write(data)
                        out.flush()
                        os.fsync(out.fileno())
                    os.replace(out.name, dest)
                check(digest(j.raw(dest, CHUNK)) == sha, "stream chunk corruption")
                chunks.append([sha, len(data)])
                added.add("training-logs/objects/" + sha)
            rows[old["name"]] = dict(
                old, chunks=chunks, size=st.st_size, sha=h.hexdigest()
            )
    if added:
        j.fs(folder / "objects")
    return rows, added


def publish(target, identity, paths, event, *, grant=None):
    folder = j.mkdir(j.direct(target) / "training-logs")
    with j.locked(folder / "publish.lock"):
        idx = folder / "index.json"
        prev = (
            j.get(idx)
            if idx.exists()
            else dict(identity=identity, files={}, attempts=[])
        )
        if idx.exists():
            validate(prev, identity)
        check(prev["identity"] == identity, "foreign training log publication")
        files, added = capture(folder, paths, prev["files"])
        attempts = list(prev["attempts"])
        if attempts:
            check(event["start_ns"] >= attempts[-1]["start_ns"], "older writer")
            if attempts[-1]["start_ns"] == event["start_ns"]:
                check(
                    "end_ns" not in attempts[-1] or event == attempts[-1],
                    "closed log attempt",
                )
                attempts.pop()
        attempts.append(event)
        doc = dict(schema=FORMAT, identity=identity, files=files, attempts=attempts)
        if prev == dict(doc, sha=digest(doc)):
            if grant:
                grant([INDEX])
            return
        if grant and added:
            grant(sorted(added))
        record = dict(doc, sha=digest(doc))
        validate(record, identity)
        check(len(j.encode(record)) <= j.META, "log manifest exceeds transport limit")
        j.put(idx, record)
        if grant:
            grant([INDEX])


@contextlib.contextmanager
def register(args, spec):
    """Register only after the training writer owns the run. No new service."""
    fd = os.environ.pop("KBAT_LOG_TICKET", None)
    if (
        not fd
        or not spec["identity"]["runtime"].get("training_logs")
        or getattr(args, "preflight_only", False)
        or getattr(args, "offline_preflight", False)
    ):
        yield
        return
    from .layout import base

    saved = {}
    try:
        log = (
            j.mkdir(
                base(args.platform, args.work_root)
                / "logs"
                / args.work_kind
                / j.name(args.run)
                / j.name(args.scope["generation"])
            )
            / "train.log"
        )
        if log.exists():
            j.file(log)
        event = dict(
            start_ns=time.time_ns(),
            resume=args.resume,
            through=args.through,
            config=spec["config"],
            identity=spec["identity"],
            scope=args.scope,
        )
        ticket = dict(
            target=str(args.backup), store=str(args.store), log=str(log), event=event
        )
        with os.fdopen(int(fd), "wb") as f:
            f.write(j.encode(ticket) + b"\n")
        with log.open("ab") as out:
            for stream in (sys.stdout, sys.stderr):
                stream.flush()
                n = stream.fileno()
                if not os.path.samestat(os.fstat(n), os.fstat(out.fileno())):
                    saved[n] = os.dup(n)
                    os.dup2(out.fileno(), n)
            print("KBAT training start", event["start_ns"], args.run, flush=True)
    except Exception as exc:
        print("Training log setup pending:", exc, file=sys.stderr, flush=True)
    try:
        yield
    except BaseException:
        if saved:
            import traceback

            traceback.print_exc()
        raise
    finally:
        for n, original in saved.items():
            (sys.stdout if n == 1 else sys.stderr).flush()
            os.dup2(original, n)
            os.close(original)


def snapshot(ticket, result=None):
    target, store, log = map(Path, (ticket["target"], ticket["store"], ticket["log"]))
    event = ticket["event"].copy()
    ident, scope = event["identity"], event["scope"]
    paths = {
        p.name: p for p in log.parent.glob("train.log*") if re.fullmatch(LOG, p.name)
    }
    paths.update(
        {
            "telemetry/" + p.name: p
            for p in (store / "telemetry").glob("*")
            if re.fullmatch(LOG, "telemetry/" + p.name)
        }
    )
    if result is not None:
        event.update(end_ns=time.time_ns(), result=result)
        if (target / "index.json").exists():
            doc = j.parse(j.raw(target / "index.json", 64 << 20))
            check(
                doc["manifest"]["identity"] == ident and doc["scope"] == scope,
                "wrong log head",
            )
            event.update(
                head=doc["manifest"]["head"],
                phase=doc["phase"],
                batch=doc["manifest"]["generation"],
            )
        event["paused"] = (store / "PAUSE").exists()
    grant = None
    if ident["runtime"].get("checkpoint", {}).get("sftp_reader"):
        from .checkpoints import reader_access

        def grant(names):
            reader_access(target, ident, scope, names)

    publish(target, digest([scope, ident]), paths, event, grant=grant)


def observe(fd, done):
    """Runs only in the CPU supervisor, after fork. Never waits on a Lab ACK."""
    while not done.wait(30):
        flush(fd)


def flush(fd, result=None):
    try:
        b = os.pread(fd, j.META, 0)
        if b.endswith(b"\n"):
            snapshot(j.parse(b), result)
    except Exception as exc:
        print("Training log publication pending:", exc, file=sys.stderr, flush=True)


def validate(doc, identity):
    body = dict(doc)
    check(
        body.pop("sha") == digest(body)
        and body["schema"] == FORMAT
        and body["identity"] == identity
        and body["attempts"],
        "wrong training log manifest",
    )
    sizes = {}
    for name, row in body["files"].items():
        check(
            name == row["name"] and re.fullmatch(r"(?:rotations/\d+/)?" + LOG, name),
            "unsafe log filename",
        )
        j.h(row["sha"])
        n = 0
        for key, size in row["chunks"]:
            check(
                type(size) is int
                and 0 < size <= CHUNK
                and sizes.setdefault(j.h(key), size) == size,
                "log chunk size",
            )
            n += size
        check(n == row["size"] and n <= j.MAX, "log length")
    check(sum(row["size"] for row in body["files"].values()) <= j.LIMIT, "log volume")
    return sizes


def assemble(folder, row):
    dst = j.direct(folder / "files" / row["name"])
    j.mkdir(dst.parent)
    off = j.file(dst).stat().st_size if dst.exists() else 0
    check(off <= row["size"], "log rollback")
    with dst.open("ab") as out:
        pos = 0
        for key, size in row["chunks"]:
            if pos + size > off:
                data = j.raw(j.obj(folder, key), CHUNK)
                out.write(data[max(0, off - pos) :])
            pos += size
        out.flush()
        os.fsync(out.fileno())
    check(j.sha(dst) == row["sha"], "assembled training log checksum")


def receive(c, d):
    from . import puller

    folder = j.mkdir(d / "training-logs")
    doc = j.parse(puller.meta(c, d, INDEX))
    sizes = validate(doc, c["identity"])
    idx = folder / "index.json"
    old = {}
    known = set()
    began = time.time_ns()
    if idx.exists():
        old = j.get(idx)
        cached = validate(old, c["identity"])
        if "end_ns" not in doc["attempts"][-1]:
            stamp = folder / "checked"
            before = j.get(stamp)["before"] if stamp.exists() else 0
            known = {
                h
                for h in cached
                if j.file(j.obj(folder, h)).stat().st_ctime_ns < before
            }
        for name, row in old["files"].items():
            check(
                doc["files"][name]["chunks"][: len(row["chunks"])] == row["chunks"],
                "log history lost",
            )
        check(
            doc["attempts"][-1]["start_ns"] >= old["attempts"][-1]["start_ns"],
            "stale log attempt",
        )
    stats = dict(payload=0, remaining=0, skipped=0, reused_partial=0, log_bytes=0)
    puller.transfer(
        c,
        folder,
        stats,
        time.time(),
        sizes,
        dict.fromkeys(sizes, "log_bytes"),
        {},
        known,
        {h: "training-logs/objects/" + h for h in sizes},
    )
    for row in doc["files"].values():
        assemble(folder, row)
    j.put(idx, doc)
    j.put(folder / "checked", dict(before=began))
    return doc, stats["payload"]


def native_snapshot(attempt, started, done):
    from .bridge import locations

    request = j.get(attempt / "request.json")
    info = request["continuity"]
    i = info["identity"]
    check(
        i["scope"] == "formal"
        and request["token"] == attempt.name
        and request["name"] == i["run"],
        "wrong attempt",
    )
    d, x = locations(request)
    export = j.direct(info["export"])
    paths = {
        "train.log" + p.name[len("console.log") :]: p
        for p in attempt.glob("console.log*")
        if re.fullmatch(r"console\.log(?:\.\d+)?", p.name)
    }
    for directory in (attempt, d, d / "telemetry", (x or d) / "logs"):
        for path in directory.glob("*"):
            name = "telemetry/" + path.name
            if re.fullmatch(LOG, name):
                check(paths.setdefault(name, path) == path, "duplicate sample name")
    event = dict(
        start_ns=started,
        identity=i,
        resume=request.get("resume", False),
        attempt=attempt.name,
    )
    if done:
        event.update(
            end_ns=time.time_ns(),
            paused=(attempt / "paused.json").exists(),
            head=j.pointer(export, "HEAD"),
        )
    publish(export, digest(i), paths, event)


def sync(c, d, key):
    from . import views, layout, unified_archive
    from src.kbat.common import ROOT

    stream, payload = receive(c, d)
    event = stream["attempts"][-1]
    i = event["identity"]
    unified = c.get("format") == "unified-v1"
    if unified:
        doc = unified_archive.index(c, d, key)
        check(
            doc["manifest"]["identity"] == i and doc["scope"] == event["scope"],
            "wrong training run",
        )
        head = doc["manifest"]["head"]
        phase = doc["phase"]
        scope = doc["scope"]
    else:
        m = j.loadpoint(d, key)
        check(m["identity"] == i and digest(i) == c["identity"], "wrong native run")
        head = key
        phase = m["phase"]
        scope = i
    complete = bool(
        "end_ns" in event
        and event.get("head") == head
        and phase in ("trained", "archived")
        and stream["files"].get("train.log", {}).get("size")
    )
    if unified and complete:
        check(i["runtime"].get("training_logs") == 1, "wrong log protocol")
        complete = (
            event.get("result", {}).get("exit") == 0
            and event["result"].get("reason") is None
            and event.get("phase") == "trained"
            and any(
                re.fullmatch(r"telemetry/nvml-candidate-\d+\.json", k)
                and v["size"]
                and stream["files"].get(k + "l", {}).get("size")
                for k, v in stream["files"].items()
            )
            and event.get("batch") == doc["manifest"]["generation"]
            and any(
                k.startswith("telemetry/events-") and v["size"]
                for k, v in stream["files"].items()
            )
        )
    report = dict(
        point=key,
        sha=stream["sha"],
        payload=payload,
        at=time.time(),
        state="TRAINING_VERIFIED" if complete else "PENDING",
    )
    folder = d / "training-logs"
    if complete:
        check(
            not any(
                re.fullmatch(j.HEX, p.name) for p in (folder / "partial").iterdir()
            ),
            "partial log transfer",
        )
        j.put(
            folder / "TRAINING_VERIFIED",
            dict(
                point=key,
                sha=stream["sha"],
                identity=c["identity"],
                head=head,
                phase=phase,
            ),
        )
    # A local navigation conflict must not invalidate a signed recovery point.
    try:
        assets = layout.base()
        views.init(ROOT, assets)
        rel = views.live(assets, d, i, scope, folder / "files")
        report["view"] = str(rel)
        if complete and not (folder / ("view-" + key)).exists():
            views.expose(assets, d, key, None, automatic=True)
            j.put(folder / ("view-" + key), str(rel))
    except Exception as exc:
        report["view_error"] = str(exc)[:220]
    return report


def verify_local(c, d, key):
    """The Lab can check the training receipt after the source is gone."""
    folder = d / "training-logs"
    if not (folder / "TRAINING_VERIFIED").exists():
        return "PENDING"
    proof = j.get(folder / "TRAINING_VERIFIED")
    if proof["point"] != key:
        return "PENDING"
    doc = j.get(folder / "index.json")
    sizes = validate(doc, c["identity"])
    check(
        proof["identity"] == c["identity"]
        and proof["sha"] == doc["sha"]
        and proof["head"] == doc["attempts"][-1]["head"],
        "wrong log receipt",
    )
    for h in sizes:
        check(j.sha(j.obj(folder, h)) == h, "corrupt archived log chunk")
    for name, row in doc["files"].items():
        check(j.sha(folder / "files" / name) == row["sha"], "corrupt archived log")
    return "TRAINING_VERIFIED"
