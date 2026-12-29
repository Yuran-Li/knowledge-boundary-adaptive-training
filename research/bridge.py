"""Formal Qwen integration. Export only completed native transactions."""

from pathlib import Path
import os, time, sys, subprocess as sp, sqlite3, contextlib, shutil, tempfile, json
from . import journal as j
from src.kbat.common import check, digest


def identity(m, instance, generation, fork=None):
    c = m["config"]
    check(
        c["model"] == "qwen3-4b"
        and m["server"] == "vast"
        and m["operation"] == "train",
        "Qwen Vast formal training only",
    )
    return dict(
        recipe=digest(c["recipe"]),
        run=j.name(m["id"]),
        method=m["method"],
        commit=m["source"]["commit"],
        content=m["source"]["content"],
        model=m["model"],
        protocol=m["protocol"],
        config=digest(c),
        order=c["order"],
        initial=c["recipe"]["initial"],
        selection=c["evaluation"]["suite"],
        scope="formal",
        total=64,
        world=[4, 4],
        generation=j.name(generation),
        instance=j.name(instance),
        fork=fork,
    )


def locations(o):
    tree = Path(o["checkout"])
    if o["method"].startswith("isdpo"):
        x = tree / "runs/research" / j.ID
        return x / "worktree/runs/train" / (j.ID + "-" + j.ARM), x
    return tree / "runs/train/1024" / o["model"] / o["name"] / o["method"], None


def members(d, x, n):
    s = f"{n:03}"
    c = j.get(d / f"commit-{s}.json")
    names = [
        f"{v}-{s}.json"
        for v in ["commit", "extra", "graded", "bound", "score", "auto", "step"]
    ]
    names += [c["file"]]
    if n == 1:
        names += ["plan.json", "experiment_config_diff.md"]
    if not x and (d / f"graded-4k-{s}.json").exists():
        names += [f"auto-4k-{s}.json", f"graded-4k-{s}.json"]
    if x:
        if n == 1:
            names += ["ema_initial.json"]
        names += [f"auto-4k-{s}.json", f"graded-4k-{s}.json"]
        g = d / "gates" / j.name(c["attempt"])
        names.append(str((g / "gate.json").relative_to(d)))
        if (g / "positions.npy").exists():
            names.append(str((g / "positions.npy").relative_to(d)))
    folder = d / "online" / ("step-" + s)
    keys = j.get(d / ("bound-" + s + ".json"))["keys"]
    for k in keys:
        for ext in (".json", ".claim", ".lp"):
            p = folder / (j.h(k) + ext)
            if p.exists() or ext == ".json":
                names.append(str(p.relative_to(d)))
    for a in ([1, 2] if n == 1 else [n + 1]):
        names.extend(
            f"online/step-{a:03}/" + k
            for k in ["adapter_config.json", "adapter_model.safetensors"]
        )
    paths = {"train/" + j.pathkey("train/" + k)[6:]: d / k for k in names}
    if x or (d / "reward_cache").exists():
        for cap in (("", "-4k") if (d / f"graded-4k-{s}.json").exists() else ("",)):
            for slot in j.get(d / f"auto{cap}-{s}.json")["slots"]:
                k = "reward_cache/" + j.h(slot["visible"]) + ".json"
                paths[k] = (x or d) / k
    return paths


def unresolved(d, n):
    p = d / "online" / f"step-{n+1:03}"
    return sorted(
        f.stem for f in p.glob("*.claim") if not f.with_suffix(".json").exists()
    )


def dbcopy(db, dst):
    with contextlib.closing(
        sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=10)
    ) as r, contextlib.closing(sqlite3.connect(dst)) as w:
        r.backup(w, pages=512)
        return dbcheck(w)


def dbcheck(db):
    db.execute("pragma trusted_schema=OFF")
    check(db.execute("pragma quick_check").fetchone() == ("ok",), "database damage")
    check(
        set(db.execute("SELECT name FROM sqlite_schema WHERE type='table'"))
        == {("generation",), ("scores",)}
        and not db.execute(
            "select 1 from sqlite_schema where type in ('trigger','view')"
        ).fetchone(),
        "unexpected SQLite objects",
    )
    inflight = []
    for key, state, data, cs in db.execute(
        "select key,status,content,checksum from generation"
    ):
        j.h(key)
        if state == "inflight":
            inflight.append(key)
        else:
            check(state == "done" and digest(data) == cs, "invalid generation cache")
    return inflight


def report_files(d, x, o, a, tmp):
    paths = {}
    actual = j.direct(Path(j.get(d / "complete.json")["path"]))
    check(
        actual.parent.parent == d and actual.name == "model.json",
        "foreign final directory",
    )
    for f in [d / "complete.json", d / "final-files.json", *actual.parent.glob("*")]:
        if f.is_file() and f.name in (
            "complete.json",
            "final-files.json",
            "model.json",
            "adapter_model.safetensors",
            "adapter_config.json",
            "README.md",
        ):
            paths["train/" + ("final/" if f.parent != d else "") + f.name] = f
    pending = []
    if not x:
        db = Path(o["checkout"]) / "cache/kbat1024" / o["model"] / "live.sqlite"
        if db.exists():
            p = tmp / "live.sqlite"
            pending = dbcopy(db, p)
            paths["evaluation/live.sqlite"] = p
        if (a / "formal-result.json").exists() and not pending and db.exists():
            paths["results/final.json"] = a / "formal-result.json"
    if x:
        db = x / "worktree/cache/eval/live.sqlite"
        if db.is_file():
            p = tmp / "live.sqlite"
            pending = dbcopy(db, p)
            paths["evaluation/live.sqlite"] = p
        for f in (x / "eval" / j.ARM).glob("*"):
            if f.name in (
                "keys.jsonl",
                "views.jsonl",
                "flash.json",
                "loaded.json",
                "archive.json",
                "omni.done",
                "first.done",
                "rest.done",
                "auto.done",
            ):
                paths["results/" + f.name] = f
            if f.name.startswith(("claims-", "commits-", "worker-")) and f.suffix in (
                ".jsonl",
                ".log",
            ):
                # Only whole, newline-terminated records within an observed byte boundary.
                with f.open("rb") as inp:
                    data = inp.read(min(f.stat().st_size, 64 << 20))
                data = data[: data.rfind(b"\n") + 1]
                if f.suffix == ".log":
                    data = b"".join(
                        line
                        for line in data.splitlines(True)
                        if line.startswith(b"{") and b'"backend_loaded"' in line
                    )
                if data:
                    dest = tmp / (f.stem + ".jsonl")
                    dest.write_bytes(data)
                    paths["results/" + dest.name] = dest
        for k in (
            "VALIDATION.json",
            "REPORT.md",
            "GRAD_QUICK.md",
            "REAL_GRAD_GATE.json",
            "topk_preflight.csv",
        ):
            if (x / k).is_file():
                paths["results/" + k] = x / k
        if (
            (a / "formal-result.json").exists()
            and (x / "VALIDATION.json").exists()
            and not pending
            and (x / "eval" / j.ARM / "auto.done").exists()
        ):
            check(
                j.get(x / "VALIDATION.json")["status"] == "PASS",
                "validation not complete",
            )
            paths["results/final.json"] = a / "formal-result.json"
    return paths, pending


def seal(a, final=False):
    o = j.get(a / "request.json")
    info = o["continuity"]
    i = info["identity"]
    export = j.direct(info["export"])
    check(
        o["formal"]
        and o["action"] == "formal"
        and i["method"] == o["method"]
        and o["name"] == i["run"]
        and o["token"] == a.name,
        "wrong job",
    )
    d, x = locations(o)
    env = j.get(a / "environment.json")
    prev = j.pointer(export, "HEAD") or j.pointer(export, "PREFIX")
    last = j.loadpoint(export, prev) if prev else None
    if last and last["phase"] == "archived":
        return prev
    n = last["batch"] if last else 0
    while n < 64 and (d / f"commit-{n+1:03}.json").exists():
        if not (d / f"graded-4k-{n+1:03}.json").exists():
            # The diagnostic receipt is produced asynchronously. Never seal a half pair.
            if final:
                raise ValueError(
                    "4K receipts pending: use last complete point, inspect scorer"
                )
            break
        n += 1
        c = j.get(d / f"commit-{n:03}.json")
        paths = members(d, x, n)
        refs = {}
        rebuilding = False
        if info.get("restore") and not x:
            restored = Path(info["restore"])
            check(
                j.sha(restored / "RESTORED") == info["receipt"],
                "restore identity changed",
            )
            meta = j.get(restored / "RESTORED")
            rebuilding = n < meta["manifest"]["batch"]
            refs = {k: v for k, v in meta.get("ancestry", {}).items() if k in paths}
            for k in refs:
                check(
                    not paths.pop(k).exists(),
                    "unexpected shadow of historical evidence",
                )
        state = "train/" + c["file"]
        check(
            c["sha"] == (refs[state][0] if state in refs else j.sha(paths[state]))
            and c["version"] == j.get(d / f"step-{n:03}.json")["post_version"],
            "bad native checkpoint",
        )
        prev = j.spool(
            export,
            paths,
            i,
            env,
            a.name,
            n,
            c["updates"],
            c["version"],
            references=refs,
            rebuilding=rebuilding,
        )
        last = j.loadpoint(export, prev)
    if not last or not j.pointer(export, "HEAD"):
        return None
    if last["environment"] != env:
        raise ValueError("changed observation within one attempt")
    log = export / "log-cursor"
    cur = j.get(log) if log.exists() else {"at": 0, "offset": 0}
    trained = (d / "complete.json").exists() and n == 64
    if (
        not final
        and time.time() - cur["at"] < 300
        and not (trained and last["phase"] == "batch")
    ):
        return prev
    with tempfile.TemporaryDirectory(dir=a) as tmp:
        tmp = Path(tmp)
        more = {}
        pending = unresolved(d, n)
        for b in range(1, n + 1):
            t = d / f"timing-{b:03}.json"
            if t.exists():
                more["train/" + t.name] = t
        console = a / "console.log"
        offset = cur["offset"]
        if console.exists():
            with console.open("rb") as f:
                f.seek(offset)
                boundary = console.stat().st_size
                while offset < boundary:
                    data = f.read(min(8 << 20, boundary - offset))
                    check(data, "log truncated")
                    length = len(data) if final else data.rfind(b"\n") + 1
                    if not length:
                        break
                    seg = tmp / f"part-{offset}"
                    seg.write_bytes(data[:length])
                    more[f"log/console-{offset}.txt"] = seg
                    offset += length
                    if not final:
                        break
        phase = "paused" if (a / "paused.json").exists() else "exit" if final else "log"
        if trained:
            other, unknown = report_files(d, x, o, a, tmp)
            more.update(other)
            pending += unknown
            phase = (
                "archived"
                if "results/final.json" in more and not pending
                else "evaluation" if "evaluation/live.sqlite" in more else "trained"
            )
        if (
            final
            and not trained
            and not pending
            and not (d / f"commit-{n+1:03}.json").exists()
        ):
            more.update(reconciled(d, x, n, last["version"]))
        if more or final or pending:
            prev = j.spool(
                export,
                more,
                i,
                env,
                a.name,
                n,
                last["updates"],
                last["version"],
                phase,
                pending,
            )
        j.put(log, dict(at=time.time(), offset=offset))
    return prev


def watch(a):
    import signal

    stopping = []
    signal.signal(signal.SIGTERM, lambda *_: stopping.append(True))
    while True:
        done = bool(stopping) or (a / "close-export").exists()
        if not done and not (a / "environment.json").exists():
            time.sleep(2)
            continue
        if done and not (a / "environment.json").exists():
            return
        try:
            k = seal(a, done)
            j.put(a / "export-status.json", dict(point=k, at=time.time(), closed=done))
        except Exception as e:
            j.put(
                a / "export-status.json",
                dict(error=str(e), at=time.time(), closed=done),
            )
            if done:
                raise
        if done:
            return
        time.sleep(5)


def job(a, main):
    o = j.get(a / "request.json")
    if o.get("split"):
        check(
            o["split"] in ("first", "second")
            and not o["formal"]
            and o["action"] == "smoke"
            and o["method"] == "isdpo-kbat"
            and o["continuity"]["identity"]["scope"] == "split",
            "invalid split",
        )
        return main(a)
    if "continuity" not in o:
        return main(a)
    check(
        o["formal"]
        and o["action"] == "formal"
        and o["operation"] == "train"
        and o["platform"] == "vast",
        "formal only",
    )
    proc = sp.Popen(
        [
            sys.executable,
            "-IB",
            str(Path(__file__).with_name("continuity.py")),
            "watch",
            "--attempt",
            str(a),
        ],
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void"),
    )
    try:
        return main(a)
    finally:
        j.put(a / "close-export", True)
        check(proc.wait() == 0, "local sealing failed, check export-status.json")


def stage(d, x, o, plan):
    info = o["continuity"]
    root = Path(info["restore"])
    meta = j.get(root / "RESTORED")
    i = meta["manifest"]["identity"]
    new = info["identity"]
    from .worker_hook import stamp

    check(
        stamp(i) == stamp(new)
        and meta["point"] == new["fork"]
        and (
            i["scope"] == "formal"
            or (
                i["scope"] == "split" and o.get("split") == "second" and not o["formal"]
            )
        ),
        "wrong parent",
    )
    check(j.sha(root / "RESTORED") == info["receipt"], "changed restore receipt")
    check(
        shutil.disk_usage(j.mkdir(d.parent)).free
        > sum(q[1] for q in meta["files"].values()) + (30 << 30),
        "insufficient staging space",
    )
    check(not d.exists(), "nonempty train directory")
    src = root / "train"
    p = j.get(src / "plan.json")
    if x:
        check(plan == p, "I-SDPO derived revision or plan changed")
    else:
        check(dict(p, directory=str(d)) == plan, "unmapped baseline config")
    # Rebind only the derived baseline directory, keeping original evidence untouched.
    tmp = Path(tempfile.mkdtemp(dir=j.mkdir(d.parent)))
    n = meta["manifest"]["batch"]
    finished = "train/complete.json" in meta["files"]
    for k, (sha, size) in meta["files"].items():
        f = root / j.pathkey(k)
        check(
            j.file(f).stat().st_size == size and j.sha(f) == sha, "restore set changed"
        )
        if k.startswith("train/"):
            if (
                k.startswith("train/online/step-%03d/" % (n + 1))
                and f.name
                not in ("adapter_model.safetensors", "adapter_config.json", "README.md")
                and x
            ):
                continue
            if x and k == "train/bound-%03d.json" % (n + 1):
                continue
            if not finished and (
                k.startswith("train/final/")
                or k in ("train/complete.json", "train/final-files.json")
            ):
                continue
            dest = tmp / k[6:]
            j.mkdir(dest.parent)
            shutil.copyfile(f, dest)
        elif k.startswith("reward_cache/"):
            dest = (x or tmp) / k
            j.mkdir(dest.parent)
            if dest.exists():
                check(j.sha(dest) == sha, "reward cache conflict")
            else:
                shutil.copyfile(f, dest)
    if finished:
        v = j.get(tmp / "complete.json")
        model = tmp / "final/model.json"
        check(
            n == 64
            and j.sha(model) == v["manifest_sha"]
            and j.get(model)["weight_id"] == v["weight_id"],
            "final model changed",
        )
        j.put(tmp / "complete.json", dict(v, path=str(d / "final/model.json")))
    if not x:
        j.put(tmp / "plan.json", plan)
        for b in range(1, n + 1):
            f = tmp / f"commit-{b:03}.json"
            v = j.get(f)
            check(v["plan"] == digest(p), "prior plan mismatch")
            j.put(f, dict(v, plan=digest(plan)))
    check(
        len(list(tmp.glob("commit-*.json"))) == n and not unresolved(tmp, n),
        "incomplete or unresolved",
    )
    for b in range(1, n + 1):
        c = j.get(tmp / f"commit-{b:03}.json")
        if j.needed(i, "train/" + c["file"], n):
            check(j.sha(tmp / c["file"]) == c["sha"], "checkpoint corruption")
        else:
            check(
                meta["ancestry"]["train/" + c["file"]][0] == c["sha"],
                "historical transaction digest",
            )
    tmp.rename(d)
    j.fs(d.parent)
    if (root / "evaluation/live.sqlite").exists():
        db = (
            x / "worktree/cache/eval/live.sqlite"
            if x
            else Path(o["checkout"]) / "cache/kbat1024" / o["model"] / "live.sqlite"
        )
        check(not db.exists(), "occupied eval cache")
        j.mkdir(db.parent)
        check(
            not dbcopy(root / "evaluation/live.sqlite", db),
            "unresolved evaluation requests",
        )
        if x:
            out = j.mkdir(x / "eval" / j.ARM)
            for k in meta["files"]:
                if not k.startswith("results/"):
                    continue
                f = root / k
                if f.name in (
                    "archive.json",
                    "omni.done",
                    "first.done",
                    "rest.done",
                    "flash.json",
                    "keys.jsonl",
                    "loaded.json",
                ) or f.name.startswith(("claims-", "commits-")):
                    shutil.copyfile(f, out / f.name)
                elif f.name.startswith("worker-"):
                    with (out / (f.stem + ".log")).open("xb") as w:
                        for line in f.read_bytes().splitlines():
                            receipt = j.parse(line)
                            check(
                                receipt["weight_id"]
                                == j.get(d / "complete.json")["weight_id"]
                                and receipt["files"]
                                == j.get(d / "final/model.json")["files"],
                                "foreign eval backend",
                            )
                            w.write(
                                j.encode(dict(receipt, adapter=str(d / "final")))
                                + b"\n"
                            )
            # Claimed slots must be exactly accounted for before another dispatch.
            with contextlib.closing(
                sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)
            ) as r:
                done = {row[0] for row in r.execute("select key from generation")}
            claims = [
                j.parse(l)["key"]
                for f in out.glob("claims-*.jsonl")
                for l in f.read_bytes().splitlines()
            ]
            reused = (
                set(j.get(out / "archive.json")["reused"])
                if (out / "archive.json").exists()
                else set()
            )
            check(
                len(claims) == len(set(claims)) and set(claims) | reused == done,
                "reconcile evaluation slots before restarting",
            )
    return n


def reconciled(d, x, n, version):
    # Never take provisional gradients, optimizer files, or claims without an answer.
    step = n + 1
    tag = f"{step:03}"
    folder = d / "online" / ("step-" + tag)
    b = d / ("bound-" + tag + ".json")
    if not b.is_file():
        return {}
    v = j.get(b)
    check(
        v["version"] == version
        and j.sha(folder / "adapter_model.safetensors") == v["adapter"],
        "foreign inflight policy",
    )
    check(len(set(v["keys"])) == 128 and v["step"] == step, "invalid inflight roster")
    paths = {"train/" + b.name: b}
    for index, key in enumerate(v["keys"]):
        f = folder / (j.h(key) + ".json")
        if not f.exists():
            continue
        r = j.get(f)
        z = r["record"]
        check(
            digest(z) == r["sha"]
            and z["key"] == key
            and z["adapter_sha"] == v["adapter"]
            and z["lora_id"] == step
            and z["seed"] == 100000 + 128 * n + index,
            "unknown trajectory",
        )
        claim = f.with_suffix(".claim")
        if claim.exists():
            check(
                j.get(claim)
                == dict(
                    step=step, version=version, seed=z["seed"], prompt=z["prompt_sha"]
                ),
                "foreign claim",
            )
        lp = f.with_suffix(".lp")
        if x:
            check(lp.exists(), "missing pre-update probabilities")
            l = j.get(lp)
            check(
                l["key"] == key
                and l["adapter"] == v["adapter"]
                and l["ids"] == digest(z["token_ids"])
                and l["prompt"] == z["prompt_sha"],
                "policy drift",
            )
        for p in (claim, f, lp):
            if p.exists():
                paths["train/" + str(p.relative_to(d))] = p
    return paths


def install_tail(o, d):
    root = Path(o["continuity"]["restore"])
    meta = j.get(root / "RESTORED")
    n = meta["manifest"]["batch"]
    prefix = "train/online/step-%03d/" % (n + 1)
    for k, (a, size) in meta["files"].items():
        if k.startswith(prefix) or k == "train/bound-%03d.json" % (n + 1):
            f = root / j.pathkey(k)
            to = d / k[6:]
            if to.exists():
                check(j.sha(to) == a, "tail conflict")
            else:
                check(j.sha(f) == a, "changed tail")
                shutil.copyfile(f, to)
    check(not unresolved(d, n), "unresolved claims after install")
    reconciled(d, True, n, meta["manifest"]["version"])
