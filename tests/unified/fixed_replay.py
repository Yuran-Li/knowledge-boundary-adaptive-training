"""Non-publishing test of the production resume path. No sampling or score dispatch.

Give --runtime the exact immutable producer checkout. Run with the official
Linux supervisor. The reference is read-only, the diagnostic ledger and scratch
are separate. Never create a new checkpoint or advance the producer ledger.
"""

import os, sys, fcntl, json, argparse
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__mp_main__":
    if os.environ.get("KBAT_ENGINE_CHILD") == "1":
        from src.kbat.engine import compatibility

        compatibility()


def reference(root, history, origin):
    import torch
    from src.kbat.common import check, read, digest
    from src.kbat.unified import launch
    from src.kbat.unified.history import History
    from src.kbat.unified.state import Journal, State
    from src.kbat.orchestration.state import checksum
    from research.scientific_config import resolve

    b = read(root / "binding.json")
    i = b["identity"]
    m = i["method"]
    rt = i["runtime"]
    check(
        i["source"] == origin
        and m == "isdpo-kbat"
        and rt["platform"] == "vast"
        and rt["suite"] == "level1"
        and rt["placement"] == "original"
        and not rt["host"]
        and not rt["pipeline"]
        and rt["wave"] == 16,
        "producer",
    )
    recipe, p = resolve(m, platform="vast")
    # JSON sorts mapping keys, while the checkpoint checksum binds insertion
    # order. Reconstruct exactly the runtime identity used by Trainer.__init__.
    profile = launch.profile(SimpleNamespace(**rt))
    native = launch.identity(i["run_id"], p, origin, dict(**profile, suite=rt["suite"]))
    check(i == native, "scientific identity")
    archive = History(history)
    check(b["history"] == archive.identity, "history")
    dev = launch.Device(SimpleNamespace(store=root, archive=archive), [], True, rt)
    dev.inputs(p, recipe)
    journal = Journal(root, i)
    journal.load(True, dev.verify_evidence)
    check(
        journal.n == 3 and read(root / "recovery.json")["head"] == journal.parent,
        "need three committed batches",
    )
    for n in range(1, 4):
        d = root / f"step-{n:03}"
        doc = read(d / "commit.json")
        pkt = torch.load(
            d / "state.pt", mmap=True, weights_only=True, map_location="cpu"
        )
        State.validate(pkt, p["recipe"], True)
        check(
            pkt["identity"] == i
            and checksum(pkt["identity"]) == checksum(native)
            and checksum(pkt) == doc["state"]
            and digest(pkt["transaction"]) == doc["transaction"]
            and (n == 1 or not pkt["transaction"]["reused"]),
            "fixed input state",
        )
    return archive, i, journal.parent


def replay(opts):
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from src.kbat.common import read, sha, check, digest, write
    from src.kbat.unified import launch, replica, telemetry
    from src.kbat.orchestration.state import checksum
    from research import source, accept
    from src.kbat.unified.state import State

    origin = source.inspect()["commit"]
    root = opts.reference
    archive, i, head = reference(root, opts.history, origin)
    print("validated", head, flush=True)
    if not opts.execute:
        return
    check(
        opts.head == head
        and opts.store
        and opts.ledger
        and opts.layer
        and opts.instance
        and opts.root,
        "explicit verified source head, layer and separate destinations required",
    )
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "0,1,2,3,4,5,6,7", "devices")
    accept.fixed_receipt(opts.root)
    check(
        accept.current_cpu(opts.root, source.inspect())["status"] == "CPU_PASS", "cpu"
    )
    launch.verify_layer(opts.layer, i["method"], "vast", existing=True)
    args = SimpleNamespace(
        **i["runtime"],
        store=opts.store,
        ledger=opts.ledger,
        isd_layer=opts.layer,
        instance=opts.instance,
        generation="fixed-replay",
        archive=archive,
        method=i["method"],
        run="replay-native-" + head[:32],
        history=opts.history,
        through=3,
        reuse_only=True,
        retired_point=None,
        fresh_compile_cache=False,
        scope=replica.publication(opts.instance, "fixed-replay"),
        backup=opts.store.parent / "scratch-mirror",
    )
    for path in (args.store, args.backup):
        replica.local_volume(path)
        check(
            not path.exists()
            and path.resolve() == path
            and not path.is_relative_to(root),
            "fresh isolated replay",
        )
    spec = launch.plan(args, origin, args.method)
    check(i | dict(run_id=args.run) == spec["identity"], "reference profile")
    args.store.mkdir(mode=0o700)
    binding = dict(identity=spec["identity"], history=archive.identity)
    write(
        args.store / "verification-only.json",
        dict(reference=head, binding=binding),
        True,
    )
    launch.space(args.store, args.backup, args.method, 0, 3, admission=True)
    # Include claims, raw actor log-probabilities and both native score views.
    # Existing adapters are checked by Device.sync against the actual student.
    for f in root.rglob("*"):
        rel = f.relative_to(root)
        if f.is_file() and (
            rel.parts[0] in ("online", "reward_cache")
            or (
                len(rel.parts) == 1
                and f.name.startswith(
                    ("bound-", "score-", "auto-", "graded-", "effective-")
                )
            )
        ):
            check(not f.is_symlink() and f.resolve() == f, "indirect input")
            replica.copy(f, args.store / rel, sha(f))

    class Replay(launch.Device):
        def score(self, n, items, delivery):
            # Journal.load already verified this entire receipt and all slot IDs.
            # consume() checks request/auto identity and derives routing again.
            check(
                n in (2, 3)
                and digest(delivery.answers)
                == read(root / f"step-{n:03}/commit.json")["evidence"]["answers"],
                "answer drift",
            )
            return read(self.root / f"effective-{n:03}.json")

        def prefill(self, *a):
            raise RuntimeError("no new probability computation")

    def match(n, job, tx):
        expected = read(root / f"step-{n:03}/commit.json")
        actual = job.state.capture(job.net, job.opt, job.cfg, job.ident, tx)
        State.validate(actual, job.cfg, True)
        expected_packet = torch.load(
            root / f"step-{n:03}/state.pt",
            mmap=True,
            weights_only=True,
            map_location="cpu",
        )
        different = [
            k for k in actual if checksum(actual[k]) != checksum(expected_packet[k])
        ]
        proof = dict(
            n=n,
            expected=expected["state"],
            actual=checksum(actual),
            different=different,
            version=actual["version"],
            updates=actual["optimizer_updates"],
            scheduler=actual["scheduler"],
            transaction=digest(tx),
            new_generations=0,
        )
        write(args.store / f"checked-{n}.json", proof, True)
        print(json.dumps(proof), flush=True)
        check(
            not different and proof["actual"] == proof["expected"], "fixed replay drift"
        )

    telemetry.enable(args.store / "telemetry")
    with launch.ownership(args, spec["identity"], None) as ledger:
        raw, reused = launch.admit(args, ledger, binding, spec)
        print("model admission reused", reused, flush=True)
        with launch.reserve(8) as cards, telemetry.monitor(cards), ThreadPoolExecutor(
            1
        ) as pool:
            svc = Replay(args, cards, raw, launch.profile(args))
            svc.executor = pool
            try:
                job = launch.Trainer(
                    args.method, i["run_id"], origin, args.store, svc, args.suite
                )
                check(job.ident == i, "trainer identity")
                with telemetry.span("load_and_restore"):
                    pkt = torch.load(
                        root / "step-001/state.pt",
                        mmap=True,
                        weights_only=True,
                        map_location="cpu",
                    )
                    job.state = State.restore(
                        pkt, job.ident, job.net, job.opt, job.cfg, True
                    )
                fp = job.sync()
                check(fp == pkt["transaction"]["adapter"], "restored adapter")
                match(1, job, pkt["transaction"])
                for n in (2, 3):
                    check(job.state.cursor == n - 1, "cursor")
                    with telemetry.span("replay_batch"):
                        fp, tx = job.batch(fp)
                    match(n, job, tx)
            finally:
                launch.shutdown(svc.train + svc.roll)
    print("FIXED_REPLAY_PASS", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime", "history", "reference", "root", "layer", "ledger", "store"):
        parser.add_argument(
            "--" + name, type=Path, required=name in ("runtime", "history", "reference")
        )
    parser.add_argument("--head")
    parser.add_argument("--instance")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--timeout-seconds", type=int)
    a = parser.parse_args()
    sys.path.insert(0, str(a.runtime))
    if a.execute and not a.timeout_seconds:
        parser.error("require supervisor timeout")
    if a.execute and sys.executable == "/usr/bin/python3":
        from src.kbat.unified.supervision import supervise

        def child():
            os.execv(
                os.environ["KBAT_PYTHON"], [os.environ["KBAT_PYTHON"], "-IB", *sys.argv]
            )

        raise SystemExit(supervise(child, a.timeout_seconds))
    if (
        a.execute
        and Path(os.readlink("/proc/" + str(os.getppid()) + "/exe")).resolve()
        != Path("/usr/bin/python3").resolve()
    ):
        parser.error("launch with /usr/bin/python3 -IB under the Linux supervisor")
    if not a.execute and os.getenv("CUDA_VISIBLE_DEVICES") != "":
        parser.error("preview is CPU-only")
    with (a.reference / ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        replay(a)


if __name__ == "__main__":
    main()
