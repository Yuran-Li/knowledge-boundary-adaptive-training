"""Read-only sealed inputs, no generation, scoring, handoff or training ledger writes.

The only checkpoint created here is a private diagnostic object. A1 continues in
memory after capture; B starts in another process from that same capture. The
second workload always uses the old policy recorded by the original producer.
"""

import argparse, fcntl, json, os, sys, hashlib, runpy
from pathlib import Path
from types import SimpleNamespace as NS


def put(path, value):
    with path.open("x") as out:
        json.dump(value, out, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())


def tensor_id(t):
    import torch

    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy()
    ).hexdigest()


def instrument(rank, out):
    """Observe the unmodified backward call, without changing its gradient."""
    import torch
    from src.kbat.unified import workers
    from src.kbat.isdpo import objective

    calculate, answer, backward = (
        workers.calculate,
        objective.answer,
        torch.Tensor.backward,
    )

    def timed(ctx, part, state):
        records = []

        def observe(net, *args, **kwargs):
            r = {"j": part[len(records)][0], "start": net.training}

            def track(t, gradient=None, *a, **kw):
                value = backward(t, gradient, *a, **kw)
                if gradient is not None and t.ndim == 2:
                    drops = [
                        m
                        for m in net.modules()
                        if isinstance(m, torch.nn.Dropout) and m.p == 0.05
                    ]
                    r.update(
                        mode=net.training,
                        drop=[len(drops), sum(m.training for m in drops)],
                        hidden=tensor_id(t),
                        upstream=tensor_id(gradient),
                        dtype=[str(t.dtype), str(gradient.dtype)],
                        rng=tensor_id(torch.cuda.get_rng_state()),
                    )
                return value

            torch.Tensor.backward = track
            try:
                row = answer(net, *args, **kwargs)
            finally:
                torch.Tensor.backward = backward
            assert r.get("mode") and r["drop"][0] == r["drop"][1] > 0
            records.append(r)
            return row

        objective.answer = observe
        try:
            n = workers.tm._step
            meta = dict(
                rank=rank,
                n=n,
                start=ctx.net.training,
                prior=tensor_id(state),
                deterministic=torch.are_deterministic_algorithms_enabled(),
                attention=ctx.net.config._attn_implementation,
                tf32=torch.backends.cuda.matmul.allow_tf32,
                sdp=[
                    torch.backends.cuda.flash_sdp_enabled(),
                    torch.backends.cuda.mem_efficient_sdp_enabled(),
                    torch.backends.cuda.math_sdp_enabled(),
                ],
                dtypes=sorted({str(p.dtype) for p in ctx.net.parameters()}),
            )
            rows, new = calculate(ctx, part, state)
            meta.update(
                records=records,
                after=hashlib.sha256(new).hexdigest(),
                end=ctx.net.training,
            )
            put(out / f"r{rank}-s{n}.json", meta)
            return rows, new
        finally:
            objective.answer = answer

    workers.calculate = timed


def auxiliary(pipe, rank, *args):
    from src.kbat.unified import workers

    instrument(rank, Path(os.environ["NUM_TRACE"]))
    workers.train_rank(pipe, rank, *args)


def fixed(root, n, dev, recipe):
    from src.kbat.common import read, check, digest, sha
    from src.kbat.isdpo import inputs
    from src.kbat.orchestration.interfaces import Rollout
    from src.kbat.science.batch import Routing

    b = read(root / f"bound-{n:03}.json")
    folder = root / f"online/step-{n:03}"
    tx = read(root / f"step-{n:03}/commit.json")["evidence"]
    receipt = read(root / f"effective-{n:03}.json")
    batch, pairs, roster = dev.prepare_batch(n)
    slots = inputs.slots(dev.cfg, pairs, n, b["version"])
    check(
        [x.key for x in slots] == b["keys"] and b["roster"] == digest(roster),
        "batch keys",
    )
    evidence = {}
    for j, k in enumerate(b["keys"]):
        sample = read(folder / (k + ".json"))
        f = folder / (k + ".lp")
        evidence[j] = dict(
            sample=sample,
            raw=read(f) if f.is_file() else None,
            claimed=(folder / (k + ".claim")).exists(),
        )
    answers = [v["sample"]["record"]["token_ids"] for v in evidence.values()]
    delivery = Rollout(b["adapter"], answers, evidence)
    shared = {
        slots[j].key: e["sample"] for j, e in evidence.items() if not e["claimed"]
    }
    inputs.validate_rollout(slots, delivery, n, b["adapter"], shared)
    check(
        digest(answers) == tx["answers"]
        and sorted(shared) == tx["reused"]
        and digest(receipt) == tx["receipt"]
        and digest(b) == tx["binding"]
        and batch == read(root / f"score-{n:03}.json")["batch"],
        "frozen inputs",
    )
    route = Routing.bind(recipe, pairs, answers, receipt["rewards"])
    route.verify(receipt)

    def forbid(*a):
        raise ValueError("sealed LP required")

    lp, src = inputs.old_probabilities(route.jobs, slots, delivery, n, forbid)
    check(
        {slots[j].key: sha(folder / (slots[j].key + ".lp")) for j in lp}
        == tx["lp_files"]
        and digest(src) == tx["sources"],
        "LP provenance",
    )
    return (
        route,
        receipt["rewards"],
        lp,
        src,
        digest([tx["binding"], tx["answers"], tx["receipt"], tx["lp_files"]]),
    )


def dump(path, vectors):
    import torch

    with path.open("xb") as f:
        for t in vectors:
            v = t.detach().cpu().contiguous()
            assert v.dtype == torch.float32
            f.write(memoryview(v.numpy()).cast("B"))
        f.flush()
        os.fsync(f.fileno())


def measure(job, dev, n, inputs, out, raw):
    import torch, numpy as np
    from src.kbat.isdpo import gate
    from src.kbat.unified import telemetry as tm
    from src.kbat.unified.update import Update
    from src.kbat.orchestration.state import checksum
    from src.kbat.common import digest

    s = job.state
    assert s.cursor == s.updates == n - 1
    dev.step = n
    tm.step(n)
    target = out / f"s{n}"
    target.mkdir(mode=0o700)
    route, tags, lp, sources, binding = inputs
    op = Update(
        job.recipe, job.plan, job.net, job.opt, s, route, tags, lp, sources, dev.buffer
    )
    layout = [(k, p.numel()) for k, p in job.net.named_parameters() if p.requires_grad]
    slots = [(j, r) for r, part in enumerate(op.parts) for j, *_ in part]
    put(target / "layout.json", dict(layout=layout, slots=slots, binding=binding))

    def save(name, values):
        dump(target / (name + ".bin"), values)

    def state(when):
        save("student_" + when, op.ps)
        save("ema_" + when, [s.ema])
        for k in ("exp_avg", "exp_avg_sq"):
            if job.opt.state:
                save(k + "_" + when, [job.opt.state[p][k] for p in op.ps])
        return dict(
            version=s.version,
            updates=s.updates,
            optimizer=checksum(job.opt.state_dict()),
            ema=tensor_id(s.ema),
            lr=job.opt.param_groups[0]["lr"],
            logical=[tensor_id(x) for x in s.streams],
            mode=job.net.training,
            torch=tensor_id(torch.get_rng_state()),
            fused=bool(job.opt.param_groups[0]["fused"]),
        )

    prior = state("pre")
    clip = gate.clip

    def observe(ps, g):
        save("combined", [p.grad for p in ps])
        clip(ps, g)
        save("clipped", [p.grad for p in ps])

    def execute(parts, calc):
        rows = dev.execute(op, parts, calc)
        # Exact FP32 per-answer rank gradients in the original host buffer.
        dump(raw / f"s{n}.bin", (op.grads[j] for j, _ in slots))
        return rows

    gate.clip = observe
    try:
        report, (branches, trace, mean) = op.apply(execute, dev.acknowledge)
    finally:
        gate.clip = clip
    save("sdpo", [branches[0]])
    save("grpo", [branches[1]])
    after = state("post")
    np.save(target / "positions.npy", trace, allow_pickle=False)
    put(
        target / "audit.json",
        dict(
            before=prior,
            after=after,
            rows=op.rows,
            mean=mean,
            report=report,
            trace=hashlib.sha256(trace.tobytes()).hexdigest(),
        ),
    )
    print(
        "captured",
        n,
        s.version,
        report["grad_sha"],
        report["clip_norm_return"],
        flush=True,
    )
    return dict(diagnostic=True, binding=binding, report=digest(report))


def run(a):
    import torch, numpy as np
    from src.kbat.common import check, read, digest, sha
    from src.kbat.unified import launch, replica, telemetry as tm, workers
    from src.kbat.unified.state import State
    from src.kbat.orchestration.state import checksum
    from research import source, accept
    # Load the adjacent test helper, never a similarly named installed package.
    reference = runpy.run_path(str(Path(__file__).with_name("fixed_replay.py")))["reference"]

    origin = source.inspect()["commit"]
    ref = a.reference
    archive, i, head = reference(ref, a.history, origin)
    check(head == a.head, "changed source chain")
    rt = i["runtime"]
    out = a.out
    args = NS(
        **rt,
        store=out / "private",
        ledger=a.ledger,
        isd_layer=a.layer,
        instance=a.instance,
        generation="numeric",
        archive=archive,
        method=i["method"],
        run="numeric-" + out.name + "-" + a.arm,
        history=a.history,
        through=2,
        reuse_only=True,
        retired_point=None,
        fresh_compile_cache=False,
        scope=replica.publication(a.instance, "numeric"),
        backup=out / "unused",
    )
    spec = launch.plan(args, origin, args.method)
    check(i | dict(run_id=args.run) == spec["identity"], "profile")
    reader = launch.Device(NS(store=ref, archive=archive), [], True, rt)
    recipe, plan = launch.resolve(args.method, platform=args.platform)
    reader.inputs(plan, recipe)
    workloads = {n: fixed(ref, n, reader, recipe) for n in (1, 2)}
    print("inputs", head, [x[-1] for x in workloads.values()], flush=True)
    if not a.execute:
        return
    check(
        os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7"
        and out.resolve() == out
        and not out.is_relative_to(ref)
        and not a.raw.is_relative_to(ref)
        and a.raw.resolve() == a.raw
        and a.raw.is_relative_to(Path("/dev/shm")),
        "isolation",
    )
    accept.fixed_receipt(a.root)
    check(accept.current_cpu(a.root, source.inspect())["status"] == "CPU_PASS", "CPU")
    launch.verify_layer(a.layer, args.method, "vast", existing=True)
    args.store.mkdir(mode=0o700)
    a.raw.mkdir(mode=0o700)
    os.environ["NUM_TRACE"] = str(out)
    tm.enable(out / "telemetry")

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)

    sealed = load(ref / "step-001/state.pt")
    with launch.ownership(args, spec["identity"], None) as ledger:
        launch.prepare_attempt(args, ledger, args.platform)
        key = launch.admission_context(args, ledger)
        check(
            launch.reusable(args.ledger / f"model-{key}.json", key, True, 16),
            "no matching preflight",
        )
        _, hit = launch.admit(
            args,
            ledger,
            dict(identity=spec["identity"], history=archive.identity),
            spec,
        )
        check(hit, "preflight drift")
        print("admission reused", key, flush=True)
        with launch.reserve(8) as cards, tm.monitor(cards):
            # No generation, regrading, simulated sync or checkpoint publication.
            # The four training ranks run production Device.build/execute unchanged.
            instrument(0, out)
            workers.train_rank = auxiliary
            dev = launch.Device(args, cards[:4], True, launch.profile(args))
            try:
                job = launch.Trainer(
                    args.method, i["run_id"], origin, args.store, dev, args.suite
                )
                check(
                    job.ident == i and not dev.roll and len(dev.train) == 3,
                    "training roles",
                )
                np.random.set_state(sealed["rng"]["numpy"])
                if a.arm in ("A1", "A2"):
                    tx = measure(job, dev, 1, workloads[1], out, a.raw)
                    pkt = job.state.capture(job.net, job.opt, job.cfg, job.ident, tx)
                    State.validate(pkt, job.cfg, True)
                    if a.arm == "A1":
                        path = out / "diagnostic-only.pt"
                        with path.open("xb") as f:
                            torch.save(pkt, f)
                            f.flush()
                            os.fsync(f.fileno())
                        check(
                            checksum(load(path)) == checksum(pkt),
                            "saved diagnostic state",
                        )
                    put(
                        out / "boundary.json",
                        dict(
                            state=checksum(pkt),
                            matching_seal={
                                k: checksum(pkt[k]) == checksum(sealed[k]) for k in pkt
                            },
                            source=head,
                        ),
                    )
                else:
                    pkt = sealed
                    if a.arm == "B":
                        parent = out.parent / "A1"
                        pkt = load(parent / "diagnostic-only.pt")
                        check(
                            (parent / "done").is_file()
                            and checksum(pkt) == read(parent / "boundary.json")["state"]
                            and pkt["transaction"]["diagnostic"]
                            and pkt["transaction"]["binding"] == workloads[1][-1],
                            "diagnostic checkpoint",
                        )
                    job.state = State.restore(
                        pkt, job.ident, job.net, job.opt, job.cfg, True
                    )
                    again = job.state.capture(
                        job.net, job.opt, job.cfg, job.ident, pkt["transaction"]
                    )
                    check(checksum(again) == checksum(pkt), "restoration mismatch")
                    put(
                        out / "boundary.json",
                        dict(
                            state=checksum(pkt), restored=checksum(again), source=head
                        ),
                    )
                measure(job, dev, 2, workloads[2], out, a.raw)
                print("NUMERIC_CAPTURE_COMPLETE", a.arm, flush=True)
            finally:
                launch.shutdown(dev.train + dev.roll)


def main():
    p = argparse.ArgumentParser()
    for k in (
        "runtime",
        "reference",
        "history",
        "layer",
        "root",
        "ledger",
        "out",
        "raw",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--head", required=True)
    p.add_argument("--arm", choices=["A1", "A2", "B", "sealed"], required=True)
    p.add_argument("--instance", required=True)
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(a.runtime))
    if a.execute and sys.executable == "/usr/bin/python3":
        from src.kbat.unified.supervision import supervise

        def child():
            os.execv(
                os.environ["KBAT_PYTHON"], [os.environ["KBAT_PYTHON"], "-IB", *sys.argv]
            )

        raise SystemExit(supervise(child, 3600))
    if a.execute:
        assert (
            Path(os.readlink("/proc/" + str(os.getppid()) + "/exe")).resolve()
            == Path("/usr/bin/python3").resolve()
        )
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    with (a.reference / ".lock").open("rb") as fd:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        run(a)


if __name__ == "__main__":
    main()
