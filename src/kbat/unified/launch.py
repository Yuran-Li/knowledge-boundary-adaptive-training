"""Independent candidate entry, explicitly selected with kbatctl candidate."""

from . import telemetry as tm

import os, sys, subprocess, fcntl
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from research.scientific_config import resolve
from ..common import ROOT, check, read, sha, digest, local, write
from ..baseline import core, execution
from ..devices import reserve
from ..handoff import WEIGHT
from .replica import replicate, local_volume
from .device import Device, immutable, seal
from .state import Journal, identity, publish
from .trainer import Trainer
from .evaluation import handoff, requests
from .workers import shutdown

METHODS = ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat")


def profile(args):
    return dict(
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


def plan(args, source, method):
    recipe, p = resolve(method)
    rt = profile(args)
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
        gpu="GPU_RUNTIME_PENDING",
    )


def verify_layer(x, method):
    check(
        x and x.resolve() == x and not (x / "PREFLIGHT.json").exists(),
        "fresh private stress checkout",
    )
    pins = read(ROOT / "tests/regression/source_pins.json")[method]
    # The formal and smoke derivatives are mutually exclusive in isd_adapt.
    check(
        not (x / "worktree/src/kbat/stage0d_limited.py").exists(),
        "formal stress tree only",
    )
    for name, h in pins.items():
        if name == "worktree/src/kbat/stage0d_limited.py":
            continue
        check(sha(local(x, name)) == h, "private layer " + name)
    check(
        sha(x / "stress.py")
        == "d11486b46608b3c329a0cb75c241468826670c3fde987d32b1b626c3ea5e4a83",
        "stress source",
    )
    protocol = read(x / "protocol.json")
    check(protocol.get("research_method", "isdpo") == method, "stress method")
    return protocol


def stress(x, method):
    protocol = verify_layer(x, method)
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


def pause(root, run, source):
    """An explicit request is observed only between durable batches."""
    local_volume(root)
    last = read(root / "recovery.json")
    ident = last["identity"]
    check(
        ident["run_id"] == run
        and ident["source"] == source
        and 0 < last["generation"] < 64,
        "no matching resumable checkpoint",
    )
    write(root / "PAUSE", dict(identity=digest(ident), after=last["generation"]), True)
    return dict(request="pause", observed=last["generation"], status="REQUESTED")


def resume_prefix(args, ident):
    """Reconcile an already reached training prefix before starting any device."""
    root = args.store
    steps = sorted(root.glob("step-*"))
    if not steps:
        check(not (root / "recovery.json").exists(), "missing checkpoint")
        return None
    if len(steps) < args.through:
        # Check the tip before admission. The controller authenticates the entire
        # prefix once under its writer lock before restoring or consuming data.
        tip = read(steps[-1] / "commit.json")
        check(
            tip["identity"] == ident
            and tip["cursor"] == len(steps)
            and sha(steps[-1] / "state.pt") == tip["sha"],
            "damaged resume tip",
        )
        return None
    device = Device(args, [], args.isd_layer, profile(args))
    with Journal(root, ident) as log:
        pkt = log.load(True, device.verify_evidence)
        check(log.n <= args.through, "cursor past requested end")
        # No training to schedule. A missing 4K diagnostic or handoff needs
        # the normal finish path; never label an incomplete prefix complete.
        if any(
            not (root / f"graded-4k-{n:03}.json").is_file() for n in range(1, log.n + 1)
        ):
            return None
        if log.n == 64 and not (root / "handoff.json").exists():
            return None
        check(
            pkt["identity"] == ident
            and sha(root / "online" / f"step-{log.n+1:03}" / WEIGHT)
            == pkt["transaction"]["adapter"],
            "resume adapter",
        )
        manifest = log.export()
    if log.n == 64:
        verify(root, ident["source"])
    replicate(root, args.backup, manifest, scope=args.scope)
    return dict(
        status="PREFIX_ALREADY_COMMITTED",
        cursor=log.n,
        head=log.parent,
        updates=pkt["optimizer_updates"],
        version=pkt["version"],
        identity=ident,
        run=False,
    )


def train(args, source):
    spec = plan(args, source, args.method)
    root = args.store
    local_volume(root)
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
        1 <= args.through <= 64 and args.resume == root.exists(),
        "explicit resume or unused store",
    )
    root.mkdir(parents=True, exist_ok=args.resume)
    with (root / ".launch").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = dict(identity=spec["identity"], history=str(args.history))
        if args.resume:
            check(read(root / "binding.json") == binding, "resume binding")
        immutable(root / "binding.json", binding)
        immutable(
            root / ".publication", dict(target=str(args.backup), scope=args.scope)
        )
        for claim in root.glob("online/*/*.claim"):
            check(claim.with_suffix(".json").is_file(), "unknown inflight generation")
        if args.resume:
            done = resume_prefix(args, spec["identity"])
            if done:
                return done
        tm.enable(root / "telemetry" if args.telemetry else None)
        tm.call(
            "admission", execution.prepare, core.Q, root / "preflight", digest(binding)
        )
        if args.wave != 16:
            # Preserve the frozen 16-probe. Re-run admission at the experimental width.
            import multiprocessing as mp
            from ..baseline.preflight import gate

            os.environ["KBAT_WAVE"] = str(args.wave)
            with tm.span("wave_admission"):
                proc = mp.get_context("spawn").Process(
                    target=gate, args=(root / "wave-preflight", digest(binding))
                )
                proc.start()
                proc.join()
                check(proc.exitcode == 0, "experimental wave rejected")
        raw = (
            tm.call("stress", stress, args.isd_layer, args.method)
            if spec["stress"]
            else None
        )
        with reserve(8) as cards, tm.monitor(cards), ThreadPoolExecutor(1) as host:
            service = Device(args, cards, raw, profile(args))
            service.executor = host
            try:
                job = Trainer(args.method, args.run, source, root, service, args.suite)
                check(job.ident == spec["identity"], "execution identity")
                result = job.run(args.through, args.resume and any(root.glob("step-*")))
                service.finish()
                return result
            finally:
                shutdown(service.train + service.roll)


def verify(root, source):
    doc = read(root / "model.json")
    ident = doc["identity"]
    _, p = resolve(ident["method"])
    check(
        ident == identity(ident["run_id"], p, source, ident["runtime"])
        and ident["backend_identity"] == "unified_cuda/1",
        "evaluation origin",
    )
    with Journal(root, ident) as j:
        pkt = j.load(True)
        state = SimpleNamespace(
            version=pkt["version"], cursor=j.n, updates=pkt["optimizer_updates"]
        )
        expect = seal(
            handoff(p, ident, state, j.parent, ident["runtime"]["suite"]),
            root / "online/step-065",
        )
        check(
            doc == expect
            and doc["files"][WEIGHT] == pkt["transaction"]["adapter"]
            and read(root / "handoff.json") == dict(model=digest(doc), head=j.parent),
            "model seal",
        )
    return doc | dict(adapter_path=str(root / doc["adapter_path"]))


def evaluate(args, source):
    check(args.store.is_dir() and args.store.resolve() == args.store, "evaluation root")
    bound = args.store / ".publication"
    if bound.exists():
        publication = read(bound)
        if publication["scope"] or args.scope:
            check(
                publication == dict(target=str(args.backup), scope=args.scope),
                "evaluation must use the training publication",
            )
    if args.backup:
        local_volume(args.backup)
    tm.enable(args.store / "telemetry" if args.telemetry else None)
    with tm.monitor(os.environ["CUDA_VISIBLE_DEVICES"].split(",")), tm.span(
        "evaluation"
    ):
        return run_evaluation(args, source)


def run_evaluation(args, source):
    from ..baseline import live, stats, protocol_guard
    from ..baseline.evaluation import lookup

    protocol_guard.verify(core.Q)
    from . import dynamic

    doc = verify(args.store, source)
    todo = []
    tasks = requests(doc)
    full = len(tasks)
    if args.through_slots is not None:
        check(1 <= args.through_slots <= full, "invalid evaluation prefix")
        tasks = tasks[: args.through_slots]
    targets = read(core.asset("level2/targets.json"))
    current = live.Live(core.Q)
    if dynamic.recover(current.cache, [(t["key"], t["request"]) for t in tasks]):
        current = live.Live(core.Q)
    for t in tasks:
        k, u, rule = t["key"], t["id"], t["scorer"]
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
    if jobs and args.eval_gpus > 1:
        dynamic.dispatch(
            current.cache, doc, jobs, args.eval_gpus, args.store / "eval-preflight"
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
        missing, gaps, items = lookup(
            [k], {k: current.existing(k, u, targets[u], rule)}, rule
        )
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
            views=len(rows),
            model=digest(read(args.store / "model.json")),
            width=args.eval_gpus,
        )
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
    if args.backup:
        manifest = read(args.store / "recovery.json")
        check(
            manifest["identity"] == doc["identity"]
            and manifest["head"] == doc["checkpoint"],
            "evaluation publication binding",
        )
        replicate(args.store, args.backup, manifest, scope=args.scope, final=True)
    return receipt
