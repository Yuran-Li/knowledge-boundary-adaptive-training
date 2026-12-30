"""Crash real Python writers. Compare every committed field with uninterrupted CPU runs."""

import json, os, random, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.kbat.common import read

METHODS = ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat")
FAULTS = ("partial", "optimizer", "sync", "ack", "renamed")
CRASH = 74


def child(base, action):
    import torch, numpy as np
    from src.kbat.unified import launch, replica

    assert launch.METHODS == METHODS
    assert "src.kbat.orchestration.simulation" not in sys.modules
    from src.kbat.unified.offline import Offline
    from src.kbat.unified.trainer import Trainer
    from src.kbat.unified.state import Journal

    torch.set_num_threads(1)

    class Service(Offline):
        def read_batch(self, step):
            # Exercise restoration even for RNGs not used by the toy network.
            random.random()
            np.random.random()
            torch.rand(3)
            return super().read_batch(step)

        def sync(self, step, version, net):
            if action == "sync" and step == 3:
                os._exit(CRASH)
            fp, acks = super().sync(step, version, net)
            if action == "ack" and step == 3:
                return fp, acks[:-1]
            return fp, acks

    def run(folder, n, resume=False, method="isdpo", mirror=None):
        seed = 731 if resume else 42
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        root = base / folder
        svc = Service((root, base / mirror) if mirror else None)
        job = Trainer(method, "p0", "fixed-cpu-source", root, svc)
        if action == "optimizer":

            def kill_after_update(*_):
                assert job.opt.state[job.net.adapter]["step"].item() == 2
                os._exit(CRASH)

            job.opt.register_step_post_hook(kill_after_update)
        if action == "partial":

            def interrupted(packet, path):
                assert packet["cursor"] == 2 and path.parent.name.startswith(
                    ".pending-"
                )
                with path.open("wb") as f:
                    f.write(b"partial")
                    f.flush()
                    os.fsync(f.fileno())
                os._exit(CRASH)

            torch.save = interrupted
        if action == "renamed":
            original = Journal.export

            def die(log):
                if log.n == 2:
                    assert (root / "step-002/commit.json").exists()
                    os._exit(CRASH)
                return original(log)

            Journal.export = die
        if action == "drift":
            old = svc.read_batch

            def drift(step):
                torch.rand(1)
                return old(step)

            svc.read_batch = drift
        result = job.run(n, resume)
        assert result["updates"] == n - int(n >= 3)
        assert not torch.cuda.is_initialized()

    def refuse(fn, reason):
        try:
            fn()
        except ValueError as error:
            assert reason in str(error), str(error)
            return
        raise AssertionError("accepted " + reason)

    if action == "adapter":
        from src.kbat.unified.device import publish_adapter
        from src.kbat.handoff import CONFIG, WEIGHT

        def fail(stage):
            (stage / CONFIG).write_bytes(b"complete")
            (stage / WEIGHT).write_bytes(b"partial")
            os._exit(CRASH)

        publish_adapter(base / "adapter", fail, lambda _: sys.exit(2))
        raise AssertionError("adapter interruption not reached")
    if action == "write":
        for m in METHODS:
            run("direct-" + m, 5, method=m)
            run("split-" + m, 3, method=m, mirror="mirror-" + m)
        for f in FAULTS:
            run(f, 1)
        run("damaged", 4, mirror="backup")
    elif action in FAULTS:
        if action == "ack":
            refuse(lambda: run(action, 2, True), "missing or stale LoRA ACK")
            os._exit(CRASH)
        run(action, 2, True)
        raise AssertionError("fault not reached")
    elif action == "restore":
        from src.kbat.unified.device import publish_adapter
        from src.kbat.handoff import CONFIG, WEIGHT

        def finish(stage):
            for f in (CONFIG, WEIGHT):
                (stage / f).write_bytes(b"complete")
            return "validated"

        def verify(stage):
            assert all(
                (stage / f).read_bytes() == b"complete" for f in (CONFIG, WEIGHT)
            )

        assert publish_adapter(base / "adapter", finish, verify) == "validated"
        verify(base / "adapter")
        refuse(
            lambda: publish_adapter(base / "adapter", finish, verify),
            "adapter destination",
        )

        for m in METHODS:
            replica.restore(base / ("mirror-" + m), base / ("recovered-" + m))
        backup = base / "backup"

        def fallback():
            return replica.restore(backup, base / "rollback", previous_if_corrupt=True)

        refuse(fallback, "requires a corrupt")
        for folder in ("backup", "damaged"):
            (base / folder / "step-004/state.pt").write_bytes(b"corrupt")
        refuse(lambda: run("damaged", 5, True), "chain")
        refuse(lambda: replica.restore(backup, base / "reject"), "replica copy")
        assert not (base / "reject").exists()
        assert fallback()["generation"] == 3
        refuse(fallback, "fresh restore")
        (backup / "step-004/commit.json").write_text("{}")
        refuse(
            lambda: replica.restore(backup, base / "bad", previous_if_corrupt=True),
            "unverified rollback receipt",
        )
    elif action == "drift":
        refuse(lambda: run("rollback", 4, True), "replay state drift")
        assert not (base / "rollback/step-004").exists()
    elif action == "continue":
        for m in METHODS:
            for name in ("split-", "recovered-"):
                run(name + m, 5, True, m)
        for f in FAULTS:
            run(f, 5, True)
        run("rollback", 5, True, mirror="rebuilt")
        assert "replay" not in read(base / "rebuilt/index.json")["manifest"]
    else:
        raise AssertionError(action)


def main(base):
    processes = {}

    def invoke(action):
        p = subprocess.Popen([sys.executable, "-IB", __file__, str(base), action])
        processes[action] = p.pid
        assert p.wait(timeout=240) == (
            CRASH if action in (*FAULTS, "adapter") else 0
        ), action

    invoke("write")
    invoke("adapter")
    assert not (base / "adapter").exists()
    for f in FAULTS:
        invoke(f)
        assert (base / f / "step-002").exists() == (f == "renamed")
        assert read(base / f / "recovery.json")["generation"] == 1
    assert (
        next((base / "partial").glob(".pending-*/state.pt")).read_bytes() == b"partial"
    )
    for action in ("restore", "drift", "continue"):
        invoke(action)
    count = 0
    for m in METHODS:
        folders = ["split-" + m, "recovered-" + m]
        if m == "isdpo":
            folders.extend((*FAULTS, "rollback"))
        for n in range(1, 6):
            file = f"step-{n:03}/commit.json"
            direct = read(base / ("direct-" + m) / file)
            for name in folders:
                other = read(base / name / file)
                # state is a typed recursive digest, including all RNGs, EMA,
                # scheduler, optimizer moments, parameters, history and receipts.
                assert direct == other | dict(
                    sha=direct["sha"], parent=direct["parent"]
                ), (name, n)
                count += 1
    print(
        json.dumps(
            dict(
                processes=processes,
                methods=METHODS,
                exact_states=count,
                empty_batch=3,
                updates=4,
                faults=FAULTS,
                rollback="4->3->5",
            )
        )
    )


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    if len(sys.argv) > 1:
        child(Path(sys.argv[1]), sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as d:
            main(Path(d))
