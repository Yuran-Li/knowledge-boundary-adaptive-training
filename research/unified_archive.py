"""Lab reader for scoped unified replicas. Never run a model or control a job."""

import time
from . import journal as j, puller
from src.kbat.common import check, digest
from src.kbat.unified import replica, retention, epochs


def validate(c, doc, point=None):
    m, files, sizes, scope = (doc[k] for k in ("manifest", "files", "sizes", "scope"))
    n = m["generation"]
    ident = m["identity"]
    end = epochs.total(ident)
    check(
        type(n) is int and 1 <= n <= end and (doc["phase"] == "batch" or n == end),
        "invalid publication cursor or terminal",
    )
    check(
        n
        and scope == dict(instance=c["instance"], generation=c["generation"])
        and ident["run_id"] == c["run"]
        and digest([scope, ident]) == c["identity"]
        and ident["backend_identity"] in ("unified_cpu/1", "unified_cuda/1")
        and doc["seal"] == digest([m, files])
        and doc["phase"] in ("batch", "trained", "archived")
        and j.h(doc["point"]) == digest([scope, doc["seal"], sizes, doc["phase"]])
        and (point is None or point == doc["point"]),
        "untrusted publication",
    )
    check(
        len(files) <= 200000
        and all(replica.transferable(k) for k in files)
        and set(files.values()) == sizes.keys()
        and all(j.h(h) and type(v) == int and 0 < v <= j.MAX for h, v in sizes.items())
        and sum(sizes[h] for h in files.values()) <= j.LIMIT,
        "unsafe publication",
    )
    expected = retention.objects(m)
    check(files == retention.projected(m, files), "invalid projection")
    check(
        m["objects"] == expected
        and set(expected) == {k for k in files if k.startswith("step-")},
        "incomplete checkpoint set",
    )
    return doc


def index(c, d, key):
    return validate(c, j.parse(j.raw(d / "indexes" / j.h(key), 64 << 20)), key)


def summary(c, d, key):
    doc = index(c, d, key)
    return dict(batch=doc["manifest"]["generation"], phase=doc["phase"])


def checkpoint(path, rec):
    import zipfile, torch
    from src.kbat.orchestration.state import checksum
    from src.kbat.unified.state import logical_width

    with zipfile.ZipFile(j.file(path)) as z:
        entries = z.infolist()
        check(
            len(entries) < 10000
            and sum(v.file_size for v in entries) <= j.MAX
            and all(v.compress_type == zipfile.ZIP_STORED for v in entries),
            "unexpected checkpoint container",
        )
    pkt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    check(
        pkt["identity"] == rec["identity"]
        and pkt["cursor"] == rec["cursor"]
        and pkt["version"] == rec["version"]
        and ("updates" not in rec or rec["updates"] == pkt["optimizer_updates"])
        and checksum(pkt) == rec["state"]
        and digest(pkt["transaction"]) == rec["transaction"]
        and len(pkt["rng"]["logical"]) == logical_width(rec["identity"]["runtime"])
        and pkt["optimizer_updates"] == sum(bool(row["N"]) for row in pkt["history"])
        and (pkt["ema"] is not None) == rec["identity"]["method"].startswith("isdpo"),
        "unverified checkpoint contents",
    )


def verify(c, d, key, known=(), *, deep=True):
    doc = index(c, d, key)
    m, files = doc["manifest"], doc["files"]
    for h, size in doc["sizes"].items():
        p = j.file(j.obj(d, h))
        check(
            p.stat().st_size == size and (h in known or j.sha(p) == h),
            "Lab object drift",
        )

    def read(name):
        return j.get(j.obj(d, files[name]))

    parent = None
    n = m["generation"]
    ident = m["identity"]
    live = ident["backend_identity"] == "unified_cuda/1"
    if live:
        check(read("binding.json")["identity"] == ident, "launch identity")
    for i in range(1, n + 1):
        rec = read(f"step-{i:03}/commit.json")
        tx = rec["evidence"]
        check(
            rec["identity"] == ident
            and rec["cursor"] == i
            and rec["parent"] == parent
            and j.h(rec["sha"])
            and (
                not retention.keep(m, retention.state(i))
                or rec["sha"] == files[retention.state(i)]
            )
            and j.h(rec["state"])
            and rec["transaction"] == digest(tx)
            and tx["after"] == rec["version"],
            "transaction chain",
        )
        if deep and retention.keep(m, retention.state(i)) and rec["sha"] not in known:
            checkpoint(j.obj(d, rec["sha"]), rec)
        parent = digest(rec)
        if str(i) in m.get("retention", {}).get("metrics", {}):
            check(
                read(f"validation-{i:03}.json")
                == dict(
                    step=i,
                    config=digest(retention.config(ident)["best"]),
                    identity=digest(ident),
                    student=rec["version"],
                    value=m["retention"]["metrics"][str(i)],
                ),
                "invalid best observation",
            )
        if live:
            for k, field in (
                ("bound", "binding"),
                ("score", "request"),
                (
                    "effective" if ident["method"].startswith("isdpo") else "graded",
                    "receipt",
                ),
            ):
                check(digest(read(f"{k}-{i:03}.json")) == tx[field], "online receipt")
            folder = f"online/step-{i:03}/"
            bound = read(f"bound-{i:03}.json")
            graded = read(f"graded-{i:03}.json")
            check(
                graded["request"] == tx["request"]
                and graded["auto"] == files[f"auto-{i:03}.json"],
                "score evidence",
            )
            evidence = tx["diagnostics"]
            check(
                f"diagnostics-{i:03}.json" in evidence
                and all(files[k] == h for k, h in evidence.items()),
                "missing diagnostic sidecars",
            )
            check(
                set(tx["reused"]) <= set(bound["keys"])
                and all(
                    (folder + k + ".claim" in files) == (k not in tx["reused"])
                    for k in bound["keys"]
                ),
                "training claim coverage",
            )
            if epochs.total(ident) > epochs.BATCHES:
                check(
                    i == 1
                    and len(tx["reused"]) == epochs.SLOTS
                    or i > 1
                    and not tx["reused"],
                    "multi-epoch history boundary",
                )
                if retention.epoch_export(ident, i):
                    prefix = epochs.model_dir(i) + "/"
                    student = read(prefix + "model.json")
                    check(
                        student["source"] == "unified_epoch"
                        and student["identity"] == ident
                        and student["steps"] == i
                        and student["commit"] == rec
                        and student["checkpoint"] == parent
                        and student["updates"] == rec["updates"]
                        and student["files"]["adapter_model.safetensors"]
                        == tx["adapter"]
                        and all(
                            files[prefix + k] == student["files"][k]
                            for k in (
                                "adapter_model.safetensors",
                                "adapter_config.json",
                            )
                        ),
                        "epoch model receipt",
                    )
            if doc["phase"] == "archived":
                diagnostic = read(f"graded-4k-{i:03}.json")
                check(
                    diagnostic["request"] == tx["request"]
                    and diagnostic["auto"] == files[f"auto-4k-{i:03}.json"],
                    "4K evidence",
                )
            check(
                len(bound["keys"]) == len(set(bound["keys"])) == 128
                and folder + "adapter_config.json" in files
                and f"online/step-{i+1:03}/adapter_config.json" in files
                and (
                    not retention.keep(m, retention.weight(i - 1))
                    or files[retention.weight(i - 1)] == bound["adapter"]
                )
                and (
                    i == 1
                    or bound["adapter"]
                    == read(f"step-{i-1:03}/commit.json")["evidence"]["adapter"]
                )
                and all(folder + k + ".json" in files for k in bound["keys"])
                and all(
                    files[folder + k + ".lp"] == h for k, h in tx["lp_files"].items()
                )
                and (
                    not retention.keep(m, retention.weight(i))
                    or files[retention.weight(i)] == tx["adapter"]
                ),
                "online recovery coverage",
            )
            if deep and rec["sha"] not in known:
                answers = []
                for slot, k in enumerate(bound["keys"]):
                    sample = read(folder + k + ".json")
                    r = sample["record"]
                    check(
                        digest(r) == sample["sha"]
                        and r["key"] == k
                        and r["adapter_sha"] == bound["adapter"],
                        "sample identity",
                    )
                    check(
                        r["seed"] == 100000 + 128 * (i - 1) + slot
                        and r["cap"] == 8192
                        and r["lora_id"] == i,
                        "sample slot",
                    )
                    if k not in tx["reused"]:
                        check(
                            read(folder + k + ".claim")
                            == dict(
                                step=i,
                                seed=r["seed"],
                                prompt=r["prompt_sha"],
                                version=tx["before"],
                            ),
                            "claim mismatch",
                        )
                    answers.append(r["token_ids"])
                check(digest(answers) == tx["answers"], "answer coverage")
    check(parent == m["head"], "wrong checkpoint head")
    if doc["phase"] in ("trained", "archived"):
        model = read("model.json")
        check(
            n == epochs.total(ident)
            and live
            and model["identity"] == ident
            and model["checkpoint"] == parent
            and model["source"] == "unified_cuda"
            and model["steps"] == n
            and model["updates"] > 0
            and read("handoff.json") == dict(model=digest(model), head=parent)
            and all(
                files[epochs.model_dir(n) + "/" + k] == model["files"][k]
                for k in ("adapter_model.safetensors", "adapter_config.json")
            ),
            "invalid trained handoff",
        )
    if doc["phase"] == "archived":
        report = read("evaluation/manifest.json")
        suite = ident["runtime"]["suite"]
        rows = j.parse(j.raw(j.obj(d, files["evaluation/rows.json"]), 256 << 20))
        stats = read("evaluation/report.json")
        keys = []
        cache = []
        for pos in range(0, len(rows), 2):
            pair = rows[pos : pos + 2]
            k = j.h(pair[0]["key"])
            capsule = read("evaluation/cache/" + k + ".json")
            body = capsule["body"]
            check(
                capsule["sha"] == digest(body)
                and body["key"] == k
                and len(pair) == 2
                and [r["budget"] for r in pair] == [4096, 8192]
                and all(
                    x["checksum"] == digest(x["row"])
                    and x["identity"] == x["row"]["score_key"]
                    and x["row"]["key"] == k
                    for x in body["scores"]
                )
                and [x["row"] | dict(arm=ident["method_id"]) for x in body["scores"]]
                == pair
                and all(r["output"] == digest(body["content"].encode()) for r in pair),
                "evaluation slot evidence",
            )
            keys.append(k)
            cache.append(capsule["sha"])
        check(
            report["cache"] == digest(cache)
            and report["keys"] == digest(keys)
            and len(keys) == len(set(keys)),
            "evaluation order",
        )
        check(
            isinstance(rows, list)
            and len(rows) == report["views"]
            and all(row["arm"] == ident["method_id"] for row in rows)
            and len(
                {(row["bench"], row["id"], row["draw"], row["budget"]) for row in rows}
            )
            == len(rows)
            and {row["budget"] for row in rows} == {4096, 8192}
            and stats["summary"]
            and "pairs" in stats
            and report["suite"] == suite == model["suite"]
            and report["views"] == {"level1": 2960, "level2": 48096}[suite]
            and report["model"] == digest(model)
            and report["report_manifest"] == files["evaluation/report.json"]
            and report["result_manifest"] == files["evaluation/rows.json"]
            and all(f"graded-4k-{i:03}.json" in files for i in range(1, n + 1)),
            "final evaluation incomplete",
        )
    return doc


def pull(c, d, s, t, force, probe):
    doc = validate(c, j.parse(puller.meta(c, d, "index.json")))
    key, m = doc["point"], doc["manifest"]
    check(
        not retention.config(m["identity"]).get("local_only"),
        "local-only policy cannot participate in Lab backup",
    )
    prior = j.pointer(d)
    if prior:
        old = index(c, d, prior)
        check(
            old["manifest"]["generation"] <= m["generation"]
            and retention.extends(old, doc)
            and (old["phase"] != "archived" or prior == key),
            "publication rollback or fork",
        )
    s.update(
        observed_at=time.time(),
        observed=m["generation"],
        training_logs=bool(m["identity"].get("runtime", {}).get("training_logs")),
        head=key,
        phase=doc["phase"],
        last_error=None,
    )
    j.put(d / "status", s)
    if probe or (prior == key and not force and s.get("verified_head") == key):
        return puller.status(d, c)
    # The background poll always reports lag. Only due points move VERIFIED.
    event = dict(batch=m["generation"], phase=doc["phase"])
    if prior and not force and not puller.due(s, event, key, t):
        return puller.status(d, c)
    sources = {v: k for k, v in doc["files"].items()}
    kinds = {
        h: "tensor_bytes" if k.endswith((".pt", ".safetensors")) else "science_bytes"
        for h, k in sources.items()
    }
    known = set()
    if prior and not force and doc["phase"] != "archived":
        for h in old["sizes"].keys() & doc["sizes"].keys():
            p = j.file(j.obj(d, h))
            if p.stat().st_ctime_ns < s.get("checked_ns", 0):
                known.add(h)
    began = time.time_ns()
    puller.transfer(c, d, s, t, doc["sizes"], kinds, {}, known, sources)
    path = d / "indexes" / key
    if not path.exists():
        j.put(path, doc, True)
    verify(c, d, key, known)
    # A longer, consistent prefix may be published during a slow transfer.
    latest = validate(c, j.parse(puller.meta(c, d, "index.json")))
    check(
        retention.extends(doc, latest)
        and (doc["phase"] != "archived" or latest["point"] == key),
        "upstream changed",
    )
    j.boundary()
    if retention.sparse(m["identity"]):
        # Keep a durable verification witness for each independently verified pull.
        j.put(
            d / "verified-points" / key,
            dict(point=key, batch=m["generation"], identity=c["identity"]),
        )
    j.put(d / "VERIFIED", dict(point=key, batch=m["generation"], at=time.time()))
    s.update(
        observed_at=time.time(),
        last_success=time.time(),
        batch=m["generation"],
        verified_head=key,
        checked_ns=began,
        retries=0,
        head=latest["point"],
        observed=latest["manifest"]["generation"],
        phase=latest["phase"],
    )
    j.put(d / "status", s)
    return puller.status(d, c, checked=key)


def recover(c, d, args):
    with j.locked(d / "pull.lock"):
        return _recover(c, d, args)


def _recover(c, d, args):
    check(
        args.action in ("plan", "verify", "restore") and not args.local,
        "unified archives support plan, verify and explicit restore",
    )
    key = j.pointer(d)
    check(key, "current VERIFIED required")
    if args.point and key != args.point:
        from research.checkpoints import lab_points

        check(
            args.point in lab_points(c, d, index(c, d, key)),
            "not a protected verified point",
        )
        key = args.point
    doc = verify(c, d, key)
    if args.action == "restore" and args.write:
        check(args.dest, "fresh destination required")
        replica.install(d, j.direct(args.dest), doc, objects=True)
    details = {}
    if args.action == "verify" and doc["manifest"]["identity"]["runtime"].get("training_logs"):
        from .training_logs import verify_local
        details["training_archive"] = verify_local(c, d, key)
    return dict(
        **details,
        verified=True,
        point=key,
        phase=doc["phase"],
        batches=doc["manifest"]["generation"],
        written=args.action == "restore" and args.write,
        run=False,
    )
