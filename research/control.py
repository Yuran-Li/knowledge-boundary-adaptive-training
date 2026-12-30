"""KBAT research commands. Offline by default. No automatic queue or retry."""

import os, sys, argparse, json, subprocess as sp, time, secrets, shutil, tempfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from research import records as r, source, accept
from src.kbat.baseline import core
from src.kbat.common import check, read, write, sha, digest


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = p.add_subparsers(dest="op", required=True)
    p.epilog = "Run ./kbatctl deploy --help for CPU deployment. See ./kbatctl backup --help and ./kbatctl recover --help for opt-in durable jobs."
    actions = "methods models config plan train eval resume cpu compat snapshot history list status progress logs stop pause export import compare history-state preflight smoke"
    for op in actions.split():
        a = sub.add_parser(op, allow_abbrev=False)
        if op in ("methods", "models"):
            continue
        if op in (
            "config",
            "plan",
            "train",
            "eval",
            "cpu",
            "preflight",
            "smoke",
            "compat",
        ):
            a.add_argument("--platform", choices=r.PLATFORMS, default="lab")
            a.add_argument("--root", type=Path)
        if op in ("cpu", "preflight", "smoke", "compat", "train", "eval"):
            a.add_argument("--kit", type=Path)
        if op in (
            "history",
            "config",
            "plan",
            "train",
            "eval",
            "cpu",
            "preflight",
            "history-state",
        ):
            a.add_argument("--assets", type=Path)
        if op in ("config", "plan", "train"):
            a.add_argument("--config", type=Path)
            a.add_argument("--name")
            a.add_argument("--parent")
        if op in ("config", "plan", "train", "list", "history-state"):
            a.add_argument("--method", choices=r.METHODS)
            a.add_argument("--model", choices=core.MODELS)
        if op in ("config", "plan", "train", "eval"):
            a.add_argument("--suite", choices=core.SUITES)
        if op in ("snapshot", "export", "history-state"):
            a.add_argument("--dest", required=True, type=Path)
        if op in (
            "compare",
            "import",
            "export",
            "history",
            "list",
            "status",
            "progress",
            "logs",
            "stop",
            "pause",
            "plan",
            "train",
            "eval",
            "resume",
            "smoke",
        ):
            a.add_argument("--store", type=Path)
        if op in ("status", "progress", "logs", "stop", "pause", "export", "resume"):
            a.add_argument("id")
        if op in ("logs", "progress"):
            a.add_argument("--follow", action="store_true")
        if op == "plan":
            a.add_argument("--save", action="store_true")
        if op == "cpu":
            a.add_argument("--isdpo-history", type=Path)
        if op in ("train", "resume", "eval"):
            a.add_argument("--execute-formal", action="store_true")
            a.add_argument("--timeout", type=int, default=86400)
        if op in ("train", "resume", "eval", "preflight", "smoke"):
            a.add_argument("--confirm-exclusive-gpu", action="store_true")
        if op == "train":
            a.add_argument("--export-root", type=Path)
            a.add_argument("--include-eval", action="store_true")
            a.add_argument("--instance")
            a.add_argument("--generation")
            a.add_argument("--restore", type=Path)
            a.add_argument("--receipt")
        if op == "eval":
            a.add_argument("--manifest", type=Path, required=True)
        if op == "smoke":
            a.add_argument("--execute-smoke", action="store_true")
            a.add_argument("--split-resume", choices=("first", "second"))
            a.add_argument("--smoke-id")
            a.add_argument("--lab-copy", type=Path)
            a.add_argument("--lab-receipt")
            a.add_argument(
                "--isdpo-method", choices=r.ISD_METHODS, default="isdpo-kbat"
            )
            a.add_argument("--target-report", type=Path)
        if op == "preflight":
            a.add_argument(
                "--check",
                choices=["preflight", "gpu", "nccl", "shm"],
                default="preflight",
            )
        if op == "compare":
            a.add_argument("ids", nargs="+")
            a.add_argument("--vary", default="")
        if op == "export":
            a.add_argument("--tier", choices=(1, 2, 3), type=int, default=1)
        if op == "import":
            a.add_argument("folder", type=Path)
        if op == "history-state":
            a.add_argument("--store", type=Path)
            a.add_argument("--run-id")
        if op == "list":
            for k in ("server", "seed", "protocol", "status"):
                a.add_argument("--" + k, type=int if k == "seed" else str)
    flags = [x.split("=")[0] for x in argv if x.startswith("--")]
    check(len(set(flags)) == len(flags), "duplicate option")
    a = p.parse_args(argv)
    if a.op == "train" and a.instance and a.generation and not a.export_root:
        from research.layout import base

        a.export_root = (
            base(a.platform, a.root if a.platform == "vast" else None) / "backup/runs"
        )
    if hasattr(a, "store") and a.store is None:
        from research.layout import records

        from research.layout import VAST

        platform = getattr(
            a, "platform", "vast" if BASE.is_relative_to(VAST) else "lab"
        )
        root = getattr(a, "root", None) if platform == "vast" else None
        legacy = BASE / "runs/records"
        if legacy.exists() and a.op in (
            "status",
            "progress",
            "logs",
            "pause",
            "stop",
            "resume",
            "export",
        ):
            a.store = legacy
        else:
            a.store = records(
                platform,
                root,
                "validation" if a.op == "smoke" else "runs",
            )

    for k, v in vars(a).items():
        if isinstance(v, Path):
            check(
                v.absolute() == v.resolve(), "use direct paths without symlinks or .."
            )
            setattr(a, k, v.resolve())
    return a


def resolve(a):
    def unique(items):
        check(len(dict(items)) == len(items), "duplicate config key")
        return dict(items)

    spec = (
        json.loads(a.config.read_bytes(), object_pairs_hook=unique) if a.config else {}
    )
    keys = {"name", "method", "model", "parent", "suite"}
    check(
        isinstance(spec, dict) and set(spec) <= keys,
        "unsupported key or frozen scientific variable",
    )
    spec.update({k: getattr(a, k) for k in keys if getattr(a, k) != None})
    method = spec.get("method")
    model = spec.get("model", core.Q)
    suite = spec.get("suite", "level1")
    check(
        method in r.METHODS and suite in core.SUITES and model in core.MODELS,
        "choose registered method, suite and model",
    )
    c = r.config(model, method, suite, a.platform)
    if method not in r.ISD_METHODS:
        p = core.plan(model, method)
        check(
            p["config"] == c["recipe"] and p["order_sha"] == c["order"],
            "resolved plan drift",
        )
    return r.manifest(
        c, a.platform, source.describe(), spec.get("name", method), spec.get("parent")
    )


def guard(a):
    check(
        a.confirm_exclusive_gpu == a.execute_formal and 0 < a.timeout <= 604800,
        "need both formal flags and timeout 1..604800",
    )
    if a.execute_formal:
        check(
            os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1,2,3,4,5,6,7",
            "explicit scheduler allocation of 0..7 required",
        )
        for key in ("NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS"):
            check(
                os.environ.get(key, "all") in ("all", "0,1,2,3,4,5,6,7"),
                "allocation conflict " + key,
            )


def check_request(m, request):
    cfg = r.config(m["model"], m["method"], request["suite"], request["platform"])
    check(
        request["method"] == m["method"]
        and request["name"] == m["id"]
        and request["model"] == m["model"]
        and m["config"] == cfg
        and request["plan_sha"] == digest(cfg),
        "cross-method or changed plan",
    )
    if m["method"] in r.ISD_METHODS:
        check(
            m["adapter"]["method"] == m["method"]
            and request["revision"] == m["adapter"]["revision"]
            and request["recipe_sha"] == digest(cfg["recipe"]),
            "wrong checkpoint recipe",
        )


def dispatch(a, m):
    continuity = None
    if a.op == "train" and any(
        (a.export_root, a.instance, a.generation, a.restore, a.receipt, a.include_eval)
    ):
        from research import bridge, journal

        check(
            a.export_root
            and a.instance
            and a.generation
            and bool(a.restore) == bool(a.receipt),
            "supply export-root, instance, generation and paired restore/receipt",
        )
        parent = None
        if a.restore:
            from research.worker_hook import stamp

            check(
                journal.sha(a.restore / "RESTORED") == journal.h(a.receipt),
                "restore receipt",
            )
            state = journal.get(a.restore / "RESTORED")
            old = state["manifest"]["identity"]
            check(
                old["scope"] == "formal"
                and old["method"] == m["method"]
                and not state["manifest"]["inflight"],
                "wrong method, smoke or inflight",
            )
            m["id"] = r.valid(old["run"])
            parent = journal.h(state["point"])
            check(
                stamp(old)
                == stamp(bridge.identity(m, a.instance, a.generation, parent))
                and a.generation != old["generation"],
                "config, budget, generation or source changed",
            )
            if a.execute_formal:
                from research.continuity import probe, audit_import

                audit_import(a.restore, a.receipt)
                auth = journal.get(a.restore / "TAKEOVER")
                check(
                    (
                        auth["receipt"],
                        auth["instance"],
                        auth["generation"],
                        auth["parent"],
                    )
                    == (a.receipt, a.instance, a.generation, parent)
                    and auth["fence"] in ("local", "retired", "fork"),
                    "separate permit required",
                )
                if auth["fence"] == "local":
                    v = probe(Path(auth["prior"]))
                    check(
                        v["decision"] == "INACTIVE"
                        and not v["inflight"]
                        and v["batches"] == state["manifest"]["batch"],
                        "source resumed or changed",
                    )
        identity = bridge.identity(m, a.instance, a.generation, parent)
        export = a.export_root / m["id"] / a.instance / a.generation
        check(
            not export.exists()
            and not export.is_relative_to(a.store)
            and not a.store.is_relative_to(a.export_root),
            "separate new export required",
        )
        continuity = dict(
            include_eval=a.include_eval,
            identity=identity,
            identity_sha=digest(identity),
            export=str(export),
            restore=str(a.restore) if a.restore else None,
            receipt=a.receipt,
        )
    key = m["id"]
    resume = a.op == "resume"
    job = a.store / "jobs" / key
    code = job / "source"
    model = m["model"]
    method = m["method"]
    site = m["server"]
    if not a.execute_formal:
        return dict(
            status="DRY_RUN",
            run=False,
            experiment=m,
            **({"continuity": continuity} if continuity else {})
        )
    if resume:
        prev = read(job / "launch.json")
        check("continuity" not in prev, "use verified recovery in a fresh generation")
        root = Path(prev["root"])
        check(
            prev["python"] == sys.executable
            and source.describe(code)["content"] == m["source"]["content"]
            and source.describe()["content"] == m["source"]["content"],
            "resume from exact source/interpreter",
        )
        os.environ["KBAT_DATA_ROOT"] = prev["assets"]
        core.private.cache_clear()
    else:
        root = a.root or job
        check(site != "vast" or a.root, "restored root required")
        check(
            method not in r.ISD_METHODS or a.root,
            "I-SDPO requires fresh restored closure",
        )
        check(
            site != "lab" or method in r.ISD_METHODS or not a.root,
            "Lab baseline uses --assets",
        )
        if site == "vast" or method in r.ISD_METHODS:
            check(
                len(str(root).encode()) <= 56, "short deployment path required for IPC"
            )
            check(a.kit, "kit required")
            accept.kitcheck(a.kit)
            source.check_tools(root)
            accept.fixed_receipt(root)
            if site == "vast":
                check(
                    Path(sys.prefix) == root / "runtime/env", "wrong Vast interpreter"
                )
        if continuity:
            check(
                Path(sys.prefix) == root / "runtime/env"
                and a.kit
                and sha(a.kit / "SHA256SUMS") == source.ADA_KIT,
                "matching verified deployment required",
            )
            source.compatible(root, a.kit)
            receipt = read(root / "v2-cpu" / (m["source"]["commit"] + ".json"))
            check(
                sha(receipt["path"]) == receipt["sha256"]
                and read(receipt["path"])["status"] == "CPU_PASS",
                "current CPU ticket required",
            )
        source.inspect()
        job.mkdir(parents=True, exist_ok=False)
        check(source.snapshot(code) == m["source"], "changed commit")
        c = m["config"]
        prev = dict(
            action="formal",
            integrated=True,
            operation=m["operation"],
            name=key,
            family=key,
            platform=site,
            model=model,
            method=method,
            suite=c["evaluation"]["suite"],
            plan_sha=digest(c),
            source=m["source"]["content"],
            python=sys.executable,
            root=str(root),
            assets=str(core.private()),
            output=str(job),
            checkout=str(job / "isdpo" if method in r.ISD_METHODS else code),
            ids=list("01234567"),
            port=29537,
            formal=True,
            confirmed=True,
            limits=None,
            grace=20,
        )
        if site == "vast":
            # Remember the verified kit for optional runtime checks and future resume.
            prev["gate_kit"] = str(a.kit.resolve())
        if method in r.ISD_METHODS:
            info = json.loads(
                sp.check_output(
                    [
                        "/usr/bin/python3",
                        "-IB",
                        code / "research/isdpo/build.py",
                        root,
                        job / "build",
                        site,
                        method,
                    ],
                    text=True,
                )
            )
            prev.update(
                revision=info["revision"],
                delta=info["sha256"],
                recipe_sha=digest(c["recipe"]),
                first_shared=128,
            )
            m["adapter"] = info
        if a.op == "eval":
            prev.update(manifest=str(a.manifest), manifest_sha=sha(a.manifest))
            proof(code, a.manifest)
        if continuity:
            from research import journal

            if a.restore:
                journal.put(
                    a.restore / "CLAIMED",
                    dict(generation=a.generation, job=str(job)),
                    True,
                )
            export.mkdir(parents=True, exist_ok=False)
            prev["continuity"] = continuity
            journal.put(
                export / "IDENTITY",
                dict(identity=identity, expected=digest(identity)),
                True,
            )
        write(job / "experiment.json", m, True)
        write(job / "launch.json", prev, True)
    check_request(m, prev)
    op = prev | dict(
        resume=resume,
        mode="B" if resume else "A",
        token=secrets.token_hex(16),
        submitted=time.time(),
        timeout=a.timeout,
    )
    # Supervisor and workflow must come from the pinned copy, never the moving branch.
    sys.path.insert(0, str(code / "portable"))
    import cli

    check(cli.launch(root, job, op, True) == 0, "launch failed")
    return dict(
        id=key,
        source=m["source"],
        status="SUBMITTED",
        **({"continuity": continuity} if continuity else {})
    )


def proof(code, manifest):
    doc = read(manifest)
    b = doc["baseline"]
    if b["original"]:
        return
    key = r.valid(b["run"])
    model = b["model"]
    method = b["method"]
    check(model in core.MODELS and method in core.METHODS, "invalid receipt")
    rel = Path("runs/train/1024") / model / key / method
    d = next(
        (p / rel for p in manifest.parents if (p / rel / "complete.json").is_file()),
        None,
    )
    check(
        d and read(d / "complete.json")["manifest_sha"] == sha(manifest),
        "use the original final model.json",
    )
    (code / rel).mkdir(parents=True, exist_ok=False)
    for k in ("step-064.json", "commit-064.json", "final-files.json"):
        shutil.copyfile(d / k, code / rel / k)


def evaluate(a):
    b = read(a.manifest)["baseline"]
    method = b["method"]
    check(
        method in core.METHODS or method == "initial",
        "I-SDPO uses its own Level 1 binding",
    )
    suite = a.suite or "level1"
    check(b["model"] in r.PLATFORMS[a.platform]["models"], "blocked model")
    if not a.execute_formal:
        repo = BASE
        if not b["original"]:
            r.valid(b["run"])
            repo = next(
                (p for p in a.manifest.parents if (p / "scripts/kbat.py").is_file()),
                None,
            )
            check(
                repo and source.inspect(repo)["content"] == source.inspect()["content"],
                "use producer snapshot",
            )
        return json.loads(
            sp.check_output(
                [
                    sys.executable,
                    "-IB",
                    repo / "scripts/kbat.py",
                    "eval",
                    "--model-manifest",
                    a.manifest,
                    "--suite",
                    suite,
                    "--plan",
                ]
            )
        )
    check(method != "initial", "historical initial is cache-only via this CLI")
    m = r.manifest(
        r.config(b["model"], method, suite, a.platform),
        a.platform,
        source.describe(),
        "eval-" + method,
        b["run"],
        "eval",
    )
    m["input_weight"] = read(a.manifest)["weight_id"]
    return dispatch(a, m)


def observe(a):
    job = a.store / "jobs" / r.valid(a.id)
    while True:
        v = r.get(a.store, a.id)
        if a.op == "status":
            return v
        check("attempt" in v, "local supervisor required")
        d = job / "runs" / a.id / "attempts" / v["attempt"]
        if a.op in ("pause", "stop"):
            check(v["status"] in ("RUNNING", "STARTING"), "not active")
            if a.op == "pause":
                check(
                    v["method"] in r.ISD_METHODS, "only I-SDPO supports boundary pause"
                )
            write(
                d / ("STOP" if a.op == "stop" else "PAUSE_REQUEST"),
                dict(token=d.name, time=time.time()),
                True,
            )
            return dict(request=a.op, id=a.id)
        if a.op == "logs":
            return sp.call(
                ["tail", "-n", "60", *(["-f"] if a.follow else []), d / "console.log"]
            )
        print(
            json.dumps(
                {
                    k: v.get(k)
                    for k in (
                        "id",
                        "steps",
                        "updates",
                        "status",
                        "runtime",
                        "heartbeat",
                        "checkpoint",
                    )
                }
            ),
            flush=True,
        )
        if not a.follow or v["status"] not in ("RUNNING", "STARTING", "STOPPING"):
            return
        time.sleep(3)


def main(a):
    k = a.op
    if getattr(a, "assets", None):
        os.environ["KBAT_DATA_ROOT"] = str(a.assets)
    if getattr(a, "platform", "lab") == "vast":
        check(
            a.root and not getattr(a, "assets", None),
            "use --root with Vast, never Lab assets",
        )
        os.environ["KBAT_DATA_ROOT"] = str(a.root / "stage0c/private")
    if k == "methods":
        r.verify_bindings()
        return r.METHODS
    if k == "models":
        return {m: core.cfg(m)["base"] for m in core.MODELS}
    if k == "snapshot":
        return source.snapshot(a.dest)
    if k == "compat":
        state = source.inspect()
        if a.root:
            check(a.kit, "provide --kit")
            accept.kitcheck(a.kit)
            source.check_tools(a.root)
            state["restored"] = source.compatible(a.root, a.kit)
        return state
    if k == "cpu":
        os.environ.update(
            CUDA_VISIBLE_DEVICES="",
            NVIDIA_VISIBLE_DEVICES="void",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        if a.platform == "vast":
            return accept.validate(a.root, a.kit)
        sp.run(
            [sys.executable, "-IB", BASE / "scripts/kbat.py", "verify", "--cpu"],
            check=True,
        )
        sp.run([sys.executable, "-IB", BASE / "tests/v2_lab.py"], check=True)
        if a.root:
            sp.run(
                [
                    sys.executable,
                    "-IB",
                    BASE / "tests/research_components.py",
                    a.root,
                    *([a.isdpo_history] if a.isdpo_history else []),
                ],
                check=True,
            )
        return dict(status="CPU_PASS", gpu="GPU_RUNTIME_PENDING")
    if k in ("train", "resume", "eval"):
        guard(a)
    if k in ("config", "plan", "train"):
        m = resolve(a)
        if k == "config":
            return m["config"]
        if k == "train":
            return dispatch(a, m)
        if a.save:
            r.put(a.store, m)
        return m
    if k == "eval":
        return evaluate(a)
    if k == "resume":
        v = r.get(a.store, a.id)
        check(
            v["status"]
            not in ("COMPLETE", "SUCCEEDED", "RUNNING", "STARTING", "PLANNED")
            and "attempt" in v,
            "not resumable",
        )
        return dispatch(a, v)
    if k == "history":
        return {m["id"]: r.put(a.store, m) for m in r.history(core.private())}
    if k == "history-state":
        check(a.model and a.method, "select model and method")
        rows = None
        check(not a.run_id or a.method in r.ISD_METHODS, "--run-id is for I-SDPO jobs")
        check(
            a.method != "isdpo-kbat" or a.run_id,
            "no archived isdpo-kbat run, supply the new job ID",
        )
        if a.method in r.ISD_METHODS:
            check(a.model == core.Q, "Qwen only")
            d = (
                core.private()
                / "runs/research"
                / r.ISD
                / "worktree/runs/train"
                / (r.ISD + "-" + r.ARM)
            )
            if a.run_id:
                rec = r.get(a.store, a.run_id)
                check(
                    rec["method"] == a.method and rec["model"] == a.model, "other job"
                )
                d = (
                    a.store
                    / "jobs"
                    / r.valid(a.run_id)
                    / "isdpo/runs/research"
                    / r.ISD
                    / "worktree/runs/train"
                    / (r.ISD + "-" + r.ARM)
                )
                check(
                    read(d / "plan.json")["config"] == rec["config"]["recipe"],
                    "wrong ledger recipe",
                )
            rows = []
            for f in sorted(d.glob("commit-???.json")):
                c = read(f)
                n = "%03d" % c["step"]
                step = d / ("step-" + n + ".json")
                receipt = d / ("graded-" + n + ".json")
                check(
                    sha(step) == c["row"] and sha(receipt) == c["scoring"],
                    "bad receipt",
                )
                rows.append(dict(step=read(step), receipt=read(receipt)))
            check(rows, "no committed I-SDPO history")
        items = list(r.trajectory(a.model, a.method, rows))
        write(a.dest, items, True)
        return dict(questions=len(items), sha=sha(a.dest))
    if k == "list":
        fields = ("server", "seed", "method", "model", "protocol", "status")
        return [
            {key: m.get(key) for key in (*fields, "id", "steps", "name")}
            for m in (r.get(a.store, i) for i in r.keys(a.store))
            if all(getattr(a, key) in (None, m[key]) for key in fields)
        ]
    if k == "compare":
        check(len(set(a.ids)) >= 2, "two different experiments required")
        return [
            r.compare(
                r.get(a.store, a.ids[0]),
                r.get(a.store, i),
                a.vary.split(",") if a.vary else (),
            )
            for i in a.ids[1:]
        ]
    if k == "export":
        return r.export(a.store, r.get(a.store, a.id), a.dest, a.tier)
    if k == "import":
        return r.ingest(a.store, a.folder)
    if k in ("status", "progress", "logs", "stop", "pause"):
        return observe(a)
    if k == "preflight":
        if a.platform == "lab":
            check(a.check == "preflight", "Lab uses production preflight")
            if a.confirm_exclusive_gpu:
                from src.kbat.devices import reserve

                with reserve(8) as ids:
                    return dict(available=ids)
            return dict(
                config=r.config(core.Q, "m1", "level1", "lab")["platform"],
                gpu="GPU_RUNTIME_PENDING",
            )
        source.check_tools(a.root)
        return sp.call(
            [
                "bash",
                a.root / "tools/portable/kbatctl",
                "--root",
                a.root,
                a.check,
                *(["--confirm-exclusive-gpu"] if a.confirm_exclusive_gpu else []),
            ]
        )
    if k == "smoke":
        check(a.platform == "vast" and a.kit, "Stage 1 target only")
        accept.kitcheck(a.kit)
        check(
            a.execute_smoke == a.confirm_exclusive_gpu == bool(a.target_report),
            "both flags and target report required",
        )
        return sp.call(
            [
                sys.executable,
                "-IB",
                BASE / "research/stage1/stage1.py",
                "--kit",
                a.kit,
                "--isdpo-method",
                a.isdpo_method,
                *(["--split-resume", a.split_resume] if a.split_resume else []),
                *(["--smoke-id", a.smoke_id] if a.smoke_id else []),
                *(["--lab-copy", a.lab_copy] if a.lab_copy else []),
                *(["--lab-receipt", a.lab_receipt] if a.lab_receipt else []),
                "run" if a.execute_smoke else "plan",
                "--root",
                a.root,
                "--output",
                a.store,
                *(
                    [
                        "--execute-smoke",
                        "--confirm-exclusive-gpu",
                        "--target-report",
                        a.target_report,
                    ]
                    if a.execute_smoke
                    else []
                ),
            ]
        )
    raise ValueError("unknown action")


if __name__ == "__main__":
    try:
        result = main(parse(sys.argv[1:]))
        if isinstance(result, int):
            sys.exit(result)
        if result != None:
            print(
                json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False)
            )
    except Exception as exc:
        print("BLOCKED", exc, file=sys.stderr)
        sys.exit(3)
