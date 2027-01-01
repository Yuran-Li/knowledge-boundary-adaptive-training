"""Independent candidate entry, explicitly selected with kbatctl candidate."""

from . import telemetry as tm, epochs

import os, sys, subprocess, fcntl
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from research.scientific_config import resolve
from ..common import ROOT, check, read, sha, digest, local, write
from ..baseline import core, execution
from ..devices import reserve
from ..handoff import CONFIG, WEIGHT
from .replica import replicate, local_volume
from .device import Device, immutable, seal, epoch_model, export_epoch
from .state import Journal, State, identity
from .trainer import Trainer
from .evaluation import (
    archived_epoch,
    evaluation_storage,
    fixed_slots,
    exported_student,
    ISD_REVISIONS,
    issued,
    EvaluationClaims,
)
from .evaluation import handoff, requests, finalize, cached, save_slot, cache_root
from .continuity import (
    ownership,
    space,
    prepare_attempt,
    admission_context,
    reusable,
    proof_body,
    StorageLimit,
)
from .workers import shutdown

METHODS = ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat")


def profile(args):
    rt = dict(
        platform=getattr(args, "platform", "lab"),
        train=4,
        rollout=4,
        wave=args.wave,
        adapter="peft-vllm",
        logical=4,
        telemetry=args.telemetry,
        host=args.host,
        pipeline=args.pipeline,
        placement=args.placement,
    )
    if getattr(args, "scope", None):
        # A scoped plan and its train command must agree even without --telemetry.
        rt.update(training_logs=1, telemetry=True)
    if getattr(args, "epochs", 1) != 1:
        rt["epochs"] = args.epochs
    if getattr(args, "hybrid", False):
        check(args.placement == "weighted", "hybrid requires --placement weighted")
        rt.update(train=8, rollout=8, logical=8, hybrid="resident-kv-v1")
    # Keep existing default runtime identities byte-compatible.
    if getattr(args, "rollout_order", "original") != "original":
        check(args.rollout_order == "length", "rollout order")
        rt["rollout_order"] = args.rollout_order
    if getattr(args, "checkpoint", None) is not None:
        from .retention import policy

        rt["checkpoint"] = policy(args.checkpoint)
    if getattr(args, "online_f2", None) is not None:
        rt["online_f2"] = args.online_f2.spec
    return rt


def _restore_online(plan, ident):
    if "online_f2" in ident["runtime"]:
        from ..online_f2.branch import derive

        return derive(plan, ident["runtime"]["online_f2"])
    return plan


def plan(args, source, method):
    recipe, p = resolve(
        method,
        suite=args.suite,
        platform=getattr(args, "platform", "lab"),
        epochs=getattr(args, "epochs", 1),
    )
    rt = profile(args)
    if "online_f2" in rt:
        recipe, p = args.online_f2.configure(p, rt)
    ident = identity(args.run, p, source, dict(**rt, suite=args.suite))
    return dict(
        identity=ident,
        publication_identity=(
            digest([args.scope, ident]) if getattr(args, "scope", None) else None
        ),
        recipe=vars(recipe),
        config=p["recipe"],
        order=p["order"],
        evaluation=core.cfg(args.suite),
        shared=p["budget"]["shared_first"],
        stress=recipe.zero == "SDPO",
        through=args.through,
        **(
            {"budget": dict(p["budget"], nominal_per_rank=epochs.SLOTS // rt["train"])}
            if p["recipe"]["epochs"] > 1
            else {}
        ),
        gpu="GPU_RUNTIME_PENDING",
    )


def preview(args, source, method):
    """Level 2 is an independent evaluation of a sealed Student, never an I training override."""
    if args.suite != "level2":
        return plan(args, source, method)
    training_suite = "level1" if method in ISD_REVISIONS else args.suite
    spec = plan(
        SimpleNamespace(**dict(vars(args), suite=training_suite)), source, method
    )
    return spec | dict(
        training_suite=training_suite,
        evaluation_suite=args.suite,
        evaluation=core.cfg(args.suite),
        engine=core.cfg(core.Q)["eval"],
    )


def verify_layer(x, method, platform=None, *, existing=False):
    check(
        x and x.resolve() == x and (existing or not (x / "PREFLIGHT.json").exists()),
        "fresh private stress checkout",
    )
    pins = read(ROOT / "tests/regression/source_pins.json")[method]
    # The formal and smoke derivatives are mutually exclusive in isd_adapt.
    check(
        not (x / "worktree/src/kbat/stage0d_limited.py").exists(),
        "formal stress tree only",
    )
    protocol = read(local(x, "protocol.json"))
    if platform is not None:
        # Only the embedded checkout string varies. Pin its exact line AND
        # every other byte against the independently sealed historical worker.
        worker = local(x, "nm_worker_target.py")
        source = worker.read_bytes().split(b"\n")
        check(
            source.pop(22)
            == ("shared.__path__=[str(Path(%r)/'src/kbat')]" % str(ROOT)).encode()
            and digest(b"\n".join(source))
            == "c90e76b864005921c440cd6c67c708c37f03277730e9078cc9632b16fcc1decc",
            "unapproved worker relocation",
        )
        pins["nm_worker_target.py"] = sha(worker)
        pins["monitor.py"] = (
            "8a71d3b66c7b2338b8ab3f040a32513c081784d2672a1ad1d31712df18e187f6"
        )
        if platform == "lab":
            pins["common4.py"] = {
                "isdpo": "ce210224350ea8ac2892d2ba971fd68dbc091f10538e3f3c84d58bf87f782039",
                "isdpo-kbat": "2440a53dec851a45243161a62dfe2dda8e380d48676fe85e00ab17ed9863d240",
            }[method]
        check(
            platform in ("lab", "vast")
            and protocol["commit"] == ISD_REVISIONS[method]
            and all(
                protocol["pins"][k] == pins[k]
                for k in ("monitor.py", "common4.py", "nm_worker_target.py")
            ),
            "stress protocol",
        )
        _, plan = resolve(method, platform=platform)
        check(
            protocol["training"]["I-SDPO-1024"] == plan["recipe"]
            and protocol["mixed"] == plan["components"]["mixed"],
            "stress recipe drift",
        )
        for base, table in ((x, "pins"), (x / "worktree", "code")):
            for name, h in protocol[table].items():
                check(sha(local(base, name)) == h, "stress member " + name)
    for name, h in pins.items():
        if name == "worktree/src/kbat/stage0d_limited.py":
            continue
        check(sha(local(x, name)) == h, "private layer " + name)
    check(
        sha(x / "stress.py")
        == "d11486b46608b3c329a0cb75c241468826670c3fde987d32b1b626c3ea5e4a83",
        "stress source",
    )
    check(protocol.get("research_method", "isdpo") == method, "stress method")
    return protocol


def stress(x, method, platform):
    protocol = verify_layer(x, method, platform)
    subprocess.run(
        [sys.executable, "-IBu", x / "stress.py"],
        cwd=x / "worktree",
        env=dict(os.environ, KBAT_ASSIGNED=os.environ["CUDA_VISIBLE_DEVICES"]),
        check=True,
        timeout=7200,
    )
    pre = read(x / "PREFLIGHT.json")
    direct = pre["direct"]
    check(
        pre["protocol_sha"] == sha(x / "protocol.json")
        and pre["status"] == "PASS"
        and pre["restored"]
        and pre["optimizer_steps"] == pre["scheduler_steps"] == pre["generated"] == 0
        and pre["commit"] == protocol["commit"]
        and len(pre["driver"]) == 8
        and all(v["min_free"] >= 4096 * 1024**2 for v in pre["driver"].values())
        and direct["cosine"] > 0.9995
        and direct["error"] <= 3e-7 + 0.03 * direct["reference_norm"]
        and pre["probability_max_error"] < 0.8
        and pre["probability_mean_error"] < 0.16
        and pre["wave"] == int(os.environ["KBAT_WAVE"]),
        "stress admission",
    )
    return x / "worktree/src/kbat/rawprob.py"


def wait_for_stress_release(report):
    """Drain only the just-finished probe. reserve() still owns admission and locks."""
    import time
    from ..devices import candidates

    ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    owners = {i: {str(report["table"][i]["pid"])} for i in ids}
    ext = report["external_engine"]
    owners[str(ext["device"])].add(str(ext["pid"]))

    def query(fields):
        output = subprocess.check_output(
            ["nvidia-smi", "--query-" + fields, "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        )
        return [
            [s.strip() for s in row.split(",")]
            for row in output.splitlines()
            if row.strip()
        ]

    # A process may already be gone while NVML still reports its allocation
    # or a nonzero utilization sample. A foreign PID is never a retry reason.
    deadline = time.monotonic() + 15
    for attempt in range(31):
        info = query(
            "gpu=index,uuid,memory.used,memory.total,memory.free,utilization.gpu"
        )
        apps = query("compute-apps=gpu_uuid,pid")
        ok = candidates(info, apps, os.environ)
        cards = {row[0]: row for row in info}
        pending = []
        for i in ids:
            check(i in cards, f"GPU {i}: missing after stress")
            _, uid, used, total, free, util = cards[i]
            check(uid == report["driver"][i]["uuid"], f"GPU {i}: identity changed")
            if i in ok:
                continue
            pids = {pid for gpu, pid in apps if gpu == uid}
            detail = (
                f"GPU {i}: used={used}/{total} MiB free={free} MiB "
                f"util={util}% PIDs={sorted(pids) or 'none'}"
            )
            check(not pids - owners[i], detail + " external or unknown process")
            check(
                all(x.isdigit() for x in (used, total, free, util)),
                detail + " invalid sample",
            )
            reasons = []
            if pids:
                reasons.append("stress process still visible")
            if util != "0":
                reasons.append("nonzero utilization")
            if int(free) < 0.82 * int(total) + 4096:
                reasons.append("insufficient free memory")
            check(reasons, detail + " assignment rejected")
            pending.append(detail + " " + ", ".join(reasons))
        if not pending:
            return
        remaining = deadline - time.monotonic()
        check(
            remaining > 0 and attempt < 30,
            "GPU release timeout after stress: " + " | ".join(pending),
        )
        time.sleep(min(0.5, remaining))


def pause(root, run, source):
    """An explicit request is observed only between durable batches."""
    local_volume(root)
    last = read(root / "recovery.json")
    ident = last["identity"]
    check(
        ident["run_id"] == run
        and ident["source"] == source
        and 0 < last["generation"] < epochs.total(ident),
        "no matching resumable checkpoint",
    )
    write(root / "PAUSE", dict(identity=digest(ident), after=last["generation"]), True)
    return dict(request="pause", observed=last["generation"], status="REQUESTED")


def resume_prefix(args, spec, log, pkt, ledger):
    root = args.store
    ident = spec["identity"]
    check(log.n <= args.through, "cursor past requested end")
    if pkt:
        check(
            pkt["identity"] == ident
            and sha(root / "online" / f"step-{log.n+1:03}" / WEIGHT)
            == pkt["transaction"]["adapter"],
            "resume adapter",
        )
    end = epochs.total(ident)
    if log.n < end:
        check(
            not any(
                (root / k).exists()
                for k in ("model.json", "handoff.json", "evaluation", "prefix")
            ),
            "premature terminal artifacts",
        )
    if log.n < args.through:
        return None
    if ledger and ledger.state["pending"] == "train":
        check(log.n > ledger.state["batch"], "uncommitted batch beyond prefix")
    if log.n % epochs.BATCHES == 0:
        _, plan = resolve(
            ident["method"],
            suite=args.suite,
            platform=ident["runtime"].get("platform", "lab"),
            epochs=ident["runtime"].get("epochs", 1),
        )
        plan = _restore_online(plan, ident)
        export_epoch(root, plan, ident, log.n)
    if log.n == end and pkt["optimizer_updates"]:
        state = SimpleNamespace(
            cursor=end, updates=pkt["optimizer_updates"], version=pkt["version"]
        )
        model = seal(
            handoff(plan, ident, state, log.parent, args.suite),
            root / epochs.model_dir(epochs.total(ident)),
        )
        finalize(root, model, log.parent)
    if ledger:
        from . import pipeline

        os.environ["KBAT_1024_MODEL"] = core.Q
        arm = (
            core.cfg(core.Q)["arms"]["m1"] if spec["stress"] else spec["config"]["arm"]
        )
        pipeline.diagnostics(root, arm, log.n)
    manifest = log.export()
    final = bool(
        ledger and log.n == end and (root / "evaluation/manifest.json").exists()
    )
    if final:
        verified_evaluation(root, read(root / "model.json"))
    if ledger:
        space(root, args.backup, ident["method"], log.n, log.n, admission=True)
    doc = replicate(root, args.backup, manifest, scope=args.scope, final=final)
    if ledger and (ledger.state["pending"] != "eval" or final):
        ledger.signed(doc, "eval" if ledger.state["pending"] == "eval" else "train")
    return dict(
        status="PREFIX_ALREADY_COMMITTED",
        cursor=log.n,
        head=log.parent,
        updates=pkt["optimizer_updates"],
        version=pkt["version"],
        identity=ident,
        run=False,
    )


def admit_evaluation(args, ledger, doc):
    # A training gate exercises a probe adapter, not the sealed Student. Reuse
    # the same ticket machinery, but require explicit evaluation coverage.
    from pathlib import Path

    cfg = core.cfg(core.Q)
    check(
        args.execute
        and doc["model"] == core.Q
        and doc["base"] == cfg["base"]
        and doc["engine"] == cfg["eval"]
        and set(doc["files"]) == {CONFIG, WEIGHT}
        and doc["weight_id"] == digest(dict(base=doc["base"], adapter=doc["files"]))
        and all(
            sha(local(Path(doc["adapter_path"]), k)) == h
            for k, h in doc["files"].items()
        ),
        "evaluation model drift",
    )
    profile = SimpleNamespace(
        **(
            vars(args)
            | dict(
                platform=doc["identity"]["runtime"]["platform"],
                isd_layer=None,
                wave=cfg["wave"],
                placement="original",
                host=False,
                pipeline=False,
            )
        )
    )
    return admit(profile, ledger, doc, dict(stress=False), evaluation=True)[1]


def admit(args, ledger, binding, spec, *, evaluation=False):
    from research.runtime_policy import guarded, publish
    from ..baseline.protocol_guard import verify as verify_protocol

    root = args.store
    independent = evaluation and getattr(args, "model_manifest", None) is not None
    width = args.eval_gpus if independent else 8
    prepare_attempt(args, ledger, args.platform, width=width)
    context, base = admission_context(args, ledger, with_base=True)
    signature = digest(binding)
    folder = root / "preflight"
    if evaluation:
        folder = root / "eval-preflight"
        signature = digest([binding["weight_id"], binding["engine"], core.integrity()])
        context = digest(
            [
                "independent-evaluation-v1" if independent else "evaluation-v1",
                context,
                signature,
                args.eval_gpus,
                binding["tokenizer"],
                binding["template"],
                sha(ROOT / "src/kbat/unified/dynamic.py"),
                sha(ROOT / "src/kbat/evaluation/runner.py"),
            ]
        )
    ticket = local(args.ledger, "model-" + context + ".json")
    if independent:
        from .dynamic import probe_student

        verify_protocol(core.Q)
        passed = dict(status="PASS", context=context)
        # Dispatch always checks live availability and takes device locks.
        if not args.fresh_compile_cache and ticket.exists() and guarded(ticket) == passed:
            return None, True
        publish(ticket, dict(status="RECHECK_REQUIRED"))
        with reserve(width) as cards, tm.span("admission"):
            probe_student(folder, cards, binding, ledger.state["equipment"])
        publish(ticket, passed)
        return None, False
    layer = args.isd_layer
    if not args.fresh_compile_cache and reusable(
        ticket,
        context,
        bool(layer),
        args.wave,
        evaluation=(signature, core.Q) if evaluation else None,
    ):
        verify_protocol(core.Q)
        if evaluation:
            # A cold gate reserves all eight before the scheduler selects its
            # GPU subset. Retain those live idle observations and locks on hits.
            with reserve(8):
                pass
        tm.event("admission_reused", context=context)
        return (local(layer, "worktree/src/kbat/rawprob.py") if layer else None), True
    publish(ticket, dict(status="RECHECK_REQUIRED"))
    if layer:
        check(
            not (layer / "PREFLIGHT.json").exists(),
            "expired I-SDPO admission: supply a fresh verified private layer",
        )
    paths = [folder] + ([root / "wave-preflight"] if args.wave != 16 else [])
    # The frozen wave-16 baseline probe is identical across recipes. Only
    # reuse an intact proof for this exact hybrid engine and live environment.
    # Keep its original signature. The private layer still needs its own stress.
    proofs = []
    if (
        layer
        and getattr(args, "hybrid", False)
        and args.wave == 16
        and not args.fresh_compile_cache
        and not evaluation
    ):
        prior = proof_body(
            local(args.ledger, "model-" + base + ".json"), base, False, 16
        )
        if (
            prior
            and prior["proofs"][0].get("model") == core.Q
            and (prior["proofs"][0].get("commit") == binding["identity"]["source"])
        ):
            verify_protocol(core.Q)
            proofs = prior["proofs"]
            paths = []
            tm.event("baseline_admission_reused", context=base)
    before = {p for d in paths for p in d.glob("preflight-*.json")}
    if paths:
        tm.call("admission", execution.prepare, core.Q, folder, signature)
    if args.wave != 16:
        # Preserve the frozen 16-probe. Re-run admission at the experimental width.
        import multiprocessing as mp
        from ..baseline.preflight import gate

        os.environ["KBAT_WAVE"] = str(args.wave)
        with tm.span("wave_admission"):
            proc = mp.get_context("spawn").Process(
                target=gate, args=(root / "wave-preflight", signature)
            )
            proc.start()
            proc.join()
            check(proc.exitcode == 0, "experimental wave rejected")
    raw = (
        tm.call("stress", stress, args.isd_layer, args.method, args.platform)
        if spec["stress"]
        else None
    )
    for directory in paths:
        (path,) = set(directory.glob("preflight-*.json")) - before
        proof = read(local(root, path.relative_to(root)))
        check(
            proof["status"] == "PASS"
            and proof["restored"]
            and proof["signature"] == signature
            and proof["commit"] == binding["identity"]["source"]
            and proof["model"] == core.Q
            and proof["external_engine"]["finite"]
            and len(proof["driver"]) == 8,
            "invalid model admission receipt",
        )
        proofs.append(proof)
    body = dict(
        context=context,
        proofs=proofs,
        stress=read(layer / "PREFLIGHT.json") if layer else None,
    )
    publish(ticket, dict(body=body, sha=digest(body)))
    tm.event("admission_full", context=context)
    return raw, False


def train(args, source):
    spec = plan(args, source, args.method)
    root = args.store
    local_volume(root)
    check(
        not (root / ".historical").exists(),
        "historical extraction cannot take ownership",
    )
    local_volume(args.backup)
    check(
        args.placement == "original" or args.ack_dropout_drift,
        "non-equivalent dropout mapping requires explicit experimental acknowledgement",
    )
    check(
        args.backup
        and root.resolve() == root
        and args.backup.resolve() == args.backup
        and not root.is_relative_to(args.backup)
        and not args.backup.is_relative_to(root),
        "dedicated absolute stores",
    )
    if spec["identity"]["backend_identity"] == "unified_cuda/1":
        check(args.scope and args.ledger, "ledger and publication required")
    if args.isd_layer:
        check(
            spec["stress"] and args.isd_layer.resolve() == args.isd_layer,
            "unexpected stress layer",
        )
    if args.history:
        check(
            args.history.is_dir()
            and args.history.resolve() == args.history
            and all(not p.is_relative_to(args.history) for p in (args.backup, root)),
            "sealed history",
        )
    check(
        not spec["stress"] or (args.isd_layer and args.history),
        "stress and shared history required",
    )
    check(
        1 <= args.through <= spec["config"]["steps"] and args.resume == root.exists(),
        "explicit resume or unused store",
    )
    from .history import History

    check(
        args.history or spec["config"]["epochs"] == 1,
        "multi-epoch requires sealed first batch",
    )
    args.archive = History(args.history) if args.history else None
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".launch").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = dict(
            identity=spec["identity"],
            history=args.archive.identity if args.archive else "None",
        )
        if args.resume:
            prior = read(root / "binding.json")
            check(
                prior["identity"]["runtime"].get("hybrid")
                == spec["identity"]["runtime"].get("hybrid"),
                "cross-topology resume unsupported: use the original 4+4 or hybrid 8+8 profile",
            )
            check(prior == binding, "resume binding")
        immutable(root / "binding.json", binding)
        immutable(
            root / ".publication", dict(target=str(args.backup), scope=args.scope)
        )
        for claim in root.glob("online/*/*.claim"):
            check(claim.with_suffix(".json").is_file(), "unknown inflight generation")
        tm.enable(
            root / "telemetry" if spec["identity"]["runtime"].get("telemetry", args.telemetry) else None
        )
        with Journal(root, spec["identity"]) as log:
            verifier = Device(args, [], args.isd_layer, profile(args))
            if spec["identity"]["backend_identity"] == "unified_cuda/1" and args.resume:
                recipe, p = resolve(
                    args.method,
                    suite=args.suite,
                    platform=args.platform,
                    epochs=spec["config"]["epochs"],
                )
                if getattr(args, "online_f2", None) is not None:
                    recipe, p = args.online_f2.configure(p, profile(args))
                verifier.inputs(p, recipe)
            pkt = tm.call(
                "restore_check",
                log.load,
                args.resume and any(root.glob("step-*")),
                verifier.verify_evidence,
            )
            if pkt and spec["identity"]["backend_identity"] == "unified_cuda/1":
                State.validate(pkt, spec["config"], spec["stress"])
            if (args.backup / "index.json").exists():
                prior = read(local(args.backup, "index.json"))
                check(
                    prior.get("scope") == args.scope
                    and prior["manifest"]["identity"] == spec["identity"]
                    and 0 < prior["manifest"]["generation"] <= log.n
                    and prior["seal"] == digest([prior["manifest"], prior["files"]]),
                    "conflicting mirror",
                )
                from .replica import intact

                intact(args.backup, prior["files"])
                intact(root, prior["files"])
            from research.training_logs import register

            with (
                ownership(args, spec["identity"], log.parent) as ledger,
                register(args, spec),
            ):
                if args.resume:
                    done = resume_prefix(args, spec, log, pkt, ledger)
                    if done:
                        return done
                if spec["stress"]:
                    verify_layer(
                        args.isd_layer, args.method, args.platform, existing=True
                    )
                growth = space(
                    root, args.backup, args.method, log.n, args.through, admission=True
                )
                if getattr(args, "offline_preflight", False):
                    core.snapshot(core.Q, True)
                    return dict(
                        status="OFFLINE_ADMISSION_PASS",
                        identity=spec["identity"],
                        scope=args.scope,
                        growth_bytes=growth,
                        gpu="GPU_RUNTIME_PENDING",
                        reserved=True,
                        run=False,
                    )
                raw, reused = admit(args, ledger, binding, spec)
                if getattr(args, "preflight_only", False):
                    return dict(
                        status="DEVICE_ADMISSION_PASS",
                        reused=reused,
                        run=False,
                        cursor=log.n,
                    )
                if spec["stress"] and not reused:
                    tm.call(
                        "stress_release",
                        wait_for_stress_release,
                        read(args.isd_layer / "PREFLIGHT.json"),
                    )
                with reserve(8) as cards, tm.monitor(cards), ThreadPoolExecutor(
                    1
                ) as host:
                    service = Device(args, cards, raw, profile(args))
                    service.online_f2 = getattr(args, "online_f2", None)
                    service.executor = host
                    service.ledger = ledger
                    try:
                        job = Trainer(
                            args.method, args.run, source, root, service, args.suite
                        )
                        check(job.ident == spec["identity"], "execution identity")
                        result = job.run(args.through, args.resume, loaded=(log, pkt))
                        tm.call("finish", service.finish)
                        return result
                    except StorageLimit as error:
                        return dict(
                            status="PAUSED_STORAGE",
                            cursor=log.n,
                            head=log.parent,
                            reason=str(error),
                        )
                    finally:
                        shutdown(service.train + service.roll)


def verify(root, source, *, read_only=False):
    doc = read(root / "model.json")
    ident = doc["identity"]
    _, p = resolve(
        ident["method"],
        suite=ident["runtime"]["suite"],
        platform=ident["runtime"]["platform"],
        epochs=ident["runtime"].get("epochs", 1),
    )
    p = _restore_online(p, ident)
    check(
        ident == identity(ident["run_id"], p, source, ident["runtime"])
        and ident["backend_identity"] == "unified_cuda/1",
        "evaluation origin",
    )
    j = Journal(root, ident)
    with local(root, ".lock").open("rb") if read_only else j as lock:
        if read_only:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        pkt = j.load(True)
        state = SimpleNamespace(
            version=pkt["version"], cursor=j.n, updates=pkt["optimizer_updates"]
        )
        expect = seal(
            handoff(p, ident, state, j.parent, ident["runtime"]["suite"]),
            root / epochs.model_dir(epochs.total(ident)),
        )
        check(
            doc == expect
            and doc["files"][WEIGHT] == pkt["transaction"]["adapter"]
            and read(root / "handoff.json") == dict(model=digest(doc), head=j.parent),
            "model seal",
        )
    return doc | dict(
        base_path=str(core.snapshot(core.Q)),
        adapter_path=str(root / doc["adapter_path"]),
    )


def external_student(args, source):
    """Bind a distinct evaluation to an existing export without relabelling its training run."""
    from research import records

    path = args.model_manifest.absolute()
    check(
        args.suite in core.SUITES and path.name == "model.json",
        "original Student model.json required",
    )
    objects = None
    if path.is_symlink():
        from research import journal

        data = journal.raw(path.resolve(strict=True))
        original, raw = digest(data), journal.parse(data)
        check(raw.get("source") == "unified_epoch", "not a Lab epoch")
        objects = archived_epoch(path, raw, original)
    else:
        check(path.resolve() == path, "indirect Student manifest")
        original, raw = sha(path), read(path)
    unified = raw.get("source") in ("unified_cuda", "unified_epoch")
    count = 1
    if unified:
        producer = raw["identity"]["source"]
        check(
            producer
            in (
                source,
                "ab668c3e9d962f58d61356a6a7e1404af0916993",
                "3008252575d44e3c7e51344185ef755c2543571f",
                "fd38dfb5bc89d191359afa6e3ee945136a540e2d",
                "d623cdacaaf01001658aca0a5c046c4821901080",
                "da16f2ffb4b74779cc8c8aaa808c1040c083fc19",
            ),
            "unreviewed unified producer",
        )
        train_id = raw["identity"]
        count = train_id["runtime"].get("epochs", 1)
        if raw["source"] == "unified_epoch":
            _, parent = resolve(
                train_id["method"],
                suite=train_id["runtime"]["suite"],
                platform=train_id["runtime"]["platform"],
                epochs=count,
            )
            parent = _restore_online(parent, train_id)
            check(
                train_id
                == identity(train_id["run_id"], parent, producer, train_id["runtime"])
                and raw["commit"]["identity"] == train_id
                and raw == epoch_model(path.parent, parent, raw["commit"]),
                "unverified epoch export",
            )
            adapter = path.parent
            if objects and args.action == "eval":
                from .replica import copy

                adapter = local(args.store, "student")
                for name in (CONFIG, WEIGHT):
                    copy(objects[name], local(adapter, name), raw["files"][name])
            model = dict(raw, adapter_path=str(adapter))
        else:
            model = verify(path.parent, producer, read_only=True)
        method = model["identity"]["method"]
        updates, head, adapter = (
            model["updates"],
            model["checkpoint"],
            model["adapter_path"],
        )
    else:
        producer = raw["code"]
        method = next(
            (
                m
                for m in records.ISD_METHODS
                if read(records.CFG / (m + ".json"))["method_id"] == raw["method_id"]
            ),
            raw.get("baseline", {}).get("method"),
        )
    check(method in METHODS, "unknown Student method")
    _, p = resolve(method, platform=args.platform, epochs=count)
    if unified:
        p = _restore_online(p, train_id)
    if not unified:
        updates, head, adapter = exported_student(path, raw, method, p)
    check(sha(path) == original, "manifest changed during verification")
    origin = dict(manifest=original, code=producer, checkpoint=head)
    runtime = dict(
        platform=args.platform,
        adapter="peft-vllm",
        suite=args.suite,
        purpose="independent-eval",
    )
    if count > 1:
        runtime["epochs"] = count
    prefix = args.suite + "-"
    if getattr(args, "g3_fixed", False):
        check(args.suite == "level2", "G3 requires Level 2")
        runtime["purpose"] = "acceptance-g3-fixed-v1"
        prefix = "g3-fixed-"
    if count > 1:
        prefix += str(raw["steps"]) + "-" + original[:16] + "-"
    ident = identity(prefix + raw["weight_id"], p, source, runtime)
    ident["origin"] = origin
    state = SimpleNamespace(
        cursor=raw["steps"], updates=updates, version=raw["weight_id"]
    )
    doc = handoff(
        p,
        ident,
        state,
        head,
        args.suite,
        epoch_end=raw.get("source") == "unified_epoch",
    )
    return doc | dict(
        source="independent-eval",
        files=raw["files"],
        adapter_path=str(adapter),
        base_path=str(core.snapshot(core.Q, full=args.action == "eval")),
    )


def evaluate(args, source):
    check(args.store.is_dir() and args.store.resolve() == args.store, "evaluation root")
    if getattr(args, "model_manifest", None):
        origin = args.model_manifest.resolve().parent
        view = None
        if args.model_manifest.is_symlink():
            origin = origin.parent
            view = args.model_manifest.parent.resolve().parent
        else:
            raw = read(args.model_manifest)
            if raw.get("source") == "unified_epoch" and origin.parent.name == "online":
                origin = origin.parent.parent
            elif raw.get("schema") == "kbat.model/1":
                origin = origin.parent
        for folder in (args.store, args.backup, args.ledger):
            local_volume(folder)
            if view:
                check(not folder.is_relative_to(view), "read-only Lab view")
            check(
                not folder.is_relative_to(origin) and not origin.is_relative_to(folder),
                "use independent evaluation directories",
            )
        check(
            not (args.store / "recovery.json").exists()
            and not (args.backup / "index.json").exists(),
            "do not reuse training storage",
        )
    check(
        getattr(args, "g3_fixed", False)
        or not (ROOT / "cache/kbat1024" / core.Q / ".g3-owner").exists(),
        "checkout reserved for G3",
    )
    bound = args.store / ".publication"
    if bound.exists():
        publication = read(bound)
        if publication["scope"] or args.scope:
            check(
                publication == dict(target=str(args.backup), scope=args.scope),
                "evaluation must use the training publication",
            )
    local_volume(args.store)
    local_volume(args.backup)
    check(
        not args.backup.is_relative_to(args.store)
        and not args.store.is_relative_to(args.backup),
        "publication overlap",
    )
    tm.enable(args.store / "telemetry" if args.telemetry else None)
    with tm.span("evaluation"):
        with (args.store / ".launch").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run_evaluation(args, source)


def verified_evaluation(root, doc):
    receipt = read(root / "evaluation/manifest.json")
    keys = [t["key"] for t in requests(doc)]
    check(
        receipt["keys"] == digest(keys)
        and receipt["views"] == 2 * len(keys)
        and receipt["suite"] == doc["suite"]
        and receipt["cache"] == cache_root(root, keys)
        and all(cached(root, k) for k in keys),
        "sealed evaluation cache drift",
    )
    check(
        receipt["model"] == digest(read(root / "model.json"))
        and receipt["result_manifest"] == sha(root / "evaluation/rows.json")
        and receipt["report_manifest"] == sha(root / "evaluation/report.json"),
        "sealed evaluation drift",
    )
    return receipt


def run_evaluation(args, source):
    from ..baseline import protocol_guard

    protocol_guard.verify(core.Q)

    external = getattr(args, "model_manifest", None)
    root = args.store
    doc = external_student(args, source) if external else verify(root, source)
    if external:
        immutable(root / "model.json", doc)
        immutable(
            root / ".publication", dict(target=str(args.backup), scope=args.scope)
        )
    with ownership(
        args, doc["identity"], None if external else doc["checkpoint"]
    ) as ledger:
        check(
            ledger and ledger.state["pending"] in (None, "eval"), "unresolved training"
        )
        if external:
            from .replica import copy

            # Mirror evaluation evidence only. Never publish a fictitious training chain.
            mirror = local(args.backup, doc["identity"]["run_id"])
            copy(root / "model.json", mirror / "model.json", sha(root / "model.json"))
        else:
            manifest = read(root / "recovery.json")
            check(
                manifest["identity"] == doc["identity"]
                and manifest["head"] == doc["checkpoint"],
                "evaluation publication binding",
            )
        complete = (root / "evaluation/manifest.json").exists()
        if complete:
            receipt = verified_evaluation(root, doc)
        elif external and (args.suite == "level1" or external.is_symlink()):
            with evaluation_storage(root):
                receipt = dispatch_evaluation(args, doc, ledger)
        else:
            receipt = dispatch_evaluation(args, doc, ledger)
        final = receipt.get("status") != "INCOMPLETE"
        if external:
            files = list(root.glob("evaluation/cache/*.json")) + list(
                root.glob("prefix/*.json")
            )
            if final:
                files.extend(
                    root / "evaluation" / f
                    for f in ("rows.json", "report.json", "manifest.json")
                )
            confirmed = {}
            for path in files:
                name = str(path.relative_to(root))
                confirmed[name] = sha(path)
                copy(path, local(mirror, name), confirmed[name])
            ledger.save(confirmed=confirmed, pending=None, evaluation_keys=[])
        else:
            published = replicate(
                root, args.backup, manifest, scope=args.scope, final=final
            )
            ledger.signed(published, "eval")
        return receipt


def dispatch_evaluation(args, doc, ledger):
    from ..baseline import live, stats
    from ..baseline.evaluation import lookup
    from . import dynamic

    todo = []
    tasks = requests(doc)
    full = len(tasks)
    fixed = getattr(args, "g3_fixed", False)
    if fixed:
        check(
            doc["identity"]["runtime"]["purpose"] == "acceptance-g3-fixed-v1"
            and args.through_slots is None
            and doc["suite"] == "level2",
            "invalid G3 namespace",
        )
        tasks = fixed_slots(tasks)
        # The locked Live backend uses a checkout-local SQLite journal. Never
        # share that journal with a production evaluation, even on re-entry.
        cache = ROOT / "cache/kbat1024" / core.Q
        owner = cache / ".g3-owner"
        check(
            owner.exists() or not (cache / "live.sqlite").exists(),
            "G3 requires a dedicated acceptance checkout",
        )
        immutable(owner, dict(store=str(args.store), model=digest(doc)))
    if args.through_slots is not None:
        check(1 <= args.through_slots <= full, "invalid evaluation prefix")
        tasks = tasks[: args.through_slots]
    targets = read(core.asset("level2/targets.json"))
    current = live.Live(core.Q)
    keys = [t["key"] for t in tasks]
    if fixed:
        check(set(current.cache.live) <= set(keys), "foreign G3 generations")
    for prefix in (args.store / "prefix").glob("*.json"):
        p = read(prefix)
        check(
            digest(p) == prefix.stem
            and p["model"] == digest(read(args.store / "model.json"))
            and p["through"] <= len(keys)
            and digest(keys[: p["through"]]) == p["keys"]
            and cache_root(args.store, keys[: p["through"]]) == p["cache"],
            "missing verified prefix",
        )
    outstanding = issued(ledger.state, keys)
    check(
        set(outstanding) <= set(keys)
        and all(k in current.cache.live or cached(args.store, k) for k in outstanding),
        "lost evaluation claims; reconcile before dispatch",
    )
    if dynamic.recover(current.cache, [(t["key"], t["request"]) for t in tasks]):
        current = live.Live(core.Q)
    for t in tasks:
        k, u, rule = t["key"], t["id"], t["scorer"]
        pair = cached(args.store, k)
        if pair:
            if k in current.cache.live:
                check(
                    current.existing(k, u, targets[u], rule) == pair,
                    "live evaluation conflict",
                )
        else:
            pair = current.existing(k, u, targets[u], rule)
        if not pair or set(pair) != {4096, 8192}:
            todo.append(
                (
                    doc,
                    doc["method_id"],
                    t["bench"],
                    u,
                    t["draw"],
                    k,
                    t["request"],
                    targets[u],
                    rule,
                )
            )
    jobs = [(v[5], v[6]) for v in todo if v[5] not in current.cache.live]
    if todo:
        known = set(keys) - {k for k, _ in jobs}
        current.cache = EvaluationClaims(current.cache, ledger, keys, known)
    if jobs:
        dynamic.dispatch(
            current.cache,
            doc,
            jobs,
            args.eval_gpus,
            lambda: admit_evaluation(args, ledger, doc),
        )
        current = live.Live(core.Q)
        check(
            all(current.cache.live[k][0] == "done" for k, x in jobs),
            "dynamic completion",
        )
    if todo:
        live.dispatch(current, todo, "unified", args.execute)
    current = live.Live(core.Q)
    rows = []
    for t in tasks:
        k, u, rule = t["key"], t["id"], t["scorer"]
        pair = cached(args.store, k)
        if not pair:
            pair = current.existing(k, u, targets[u], rule)
            save_slot(args.store, k, current.cache.live[k][2], pair)
        missing, gaps, items = lookup([k], {k: pair}, rule)
        check(
            not missing
            and not gaps
            and all(
                (r["id"], r["draw"], r["seed"], r["bench"])
                == (u, t["draw"], t["request"]["seed"], t["bench"])
                for r in items
            ),
            "evaluation coverage",
        )
        rows.extend(r | dict(arm=doc["method_id"]) for r in items)
    if len(tasks) < full:
        prefix = dict(
            status="INCOMPLETE",
            suite=doc["suite"],
            total=full,
            through=len(tasks),
            keys=digest([t["key"] for t in tasks]),
            rows=digest(rows),
            cache=cache_root(args.store, keys),
            views=len(rows),
            model=digest(read(args.store / "model.json")),
            width=args.eval_gpus,
        )
        if fixed:
            # Never issue a complete Level 2 manifest for an engineering sample.
            prefix["selection"] = "g3-fixed-v1"
            prefix["sample_complete"] = len(rows) == 96
            check(prefix["sample_complete"], "incomplete G3 sample")
        immutable(args.store / "prefix" / (digest(prefix) + ".json"), prefix)
        return prefix
    summary, pairs = stats.aggregate(rows, doc["spec"])
    out = args.store / "evaluation"
    out.mkdir(exist_ok=True)
    immutable(out / "rows.json", rows)
    immutable(out / "report.json", dict(summary=summary, pairs=pairs))
    receipt = dict(
        model=digest(read(args.store / "model.json")),
        suite=doc["suite"],
        keys=digest([t["key"] for t in tasks]),
        views=len(rows),
        result_manifest=sha(out / "rows.json"),
        cache=cache_root(args.store, keys),
        report_manifest=sha(out / "report.json"),
    )
    immutable(out / "manifest.json", receipt)
    write(
        out / ("runtime-" + str(__import__("time").time_ns()) + ".json"),
        dict(
            width=args.eval_gpus,
            telemetry=args.telemetry,
            model=digest(doc),
            misses=len(jobs),
        ),
        True,
    )
    return receipt
