"""CPU-only regressions for the round-two interruption boundaries."""

import os, sys, tempfile, subprocess, json, time, warnings
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research import puller, unified_archive, runtime_gate
from research.stage1 import preflight
from src.kbat.common import read, write, digest, sha
from src.kbat.baseline import live, scoring_client, core
from src.kbat.evaluation.cache import Cache
from src.kbat.unified import launch as L, continuity as ct, replica, dynamic, evaluation
from src.kbat.unified.trainer import Trainer
from src.kbat.unified.offline import Offline
import torch


def reject(fn, *args, **kw):
    try:
        fn(*args, **kw)
    except (ValueError, OSError):
        return
    raise AssertionError("unexpected success")


def stress_release(w):
    """Replay a slow CUDA teardown without starting an engine or touching a GPU."""
    ids = [str(i) for i in range(8)]
    report = dict(
        table={i: dict(pid=100 + int(i)) for i in ids},
        driver={i: dict(uuid="gpu-" + i) for i in ids},
        external_engine=dict(device="7", pid=200),
    )

    def gpu(used=0, util=0):
        return "\n".join(
            (
                f"{i},gpu-{i},{used},46068,{46068-used},{util}"
                if i == "0"
                else f"{i},gpu-{i},0,46068,46068,0"
            )
            for i in ids
        )

    idle = [gpu(), ""]
    # Observed final preflight sample on GPU 0 was 10,865,803,264 bytes.
    busy = [gpu(10362, 1), "gpu-0,100\ngpu-7,200"]
    with patch.dict(
        os.environ,
        dict(CUDA_VISIBLE_DEVICES=",".join(ids), KBAT_DEVICE_LOCKS=str(w)),
        clear=True,
    ), patch.object(time, "sleep") as sleep:
        with patch.object(
            subprocess,
            "check_output",
            side_effect=busy + [gpu(10362), ""] + [gpu(0, 1), ""] + idle * 3,
        ) as sample:
            L.wait_for_stress_release(report)
            assert sleep.call_count == 3
            with L.reserve(8) as cards:
                assert cards == ids
            assert sample.call_count == 12 and sleep.call_args.args == (5,)
        sleep.reset_mock()
        with patch.object(subprocess, "check_output", side_effect=idle):
            L.wait_for_stress_release(report)
        sleep.assert_not_called()
        with patch.object(subprocess, "check_output", side_effect=[gpu(), "gpu-0,999"]):
            reject(L.wait_for_stress_release, report)
        sleep.assert_not_called()
        # A new process during the locked second observation is still fatal.
        with patch.object(
            subprocess, "check_output", side_effect=idle * 2 + [gpu(), "gpu-0,999"]
        ):
            L.wait_for_stress_release(report)

            def claim():
                with L.reserve(8):
                    raise AssertionError("accepted foreign PID")

            reject(claim)
        sleep.reset_mock()
        with patch.object(subprocess, "check_output", side_effect=busy * 31):
            try:
                L.wait_for_stress_release(report)
            except ValueError as error:
                assert all(
                    word in str(error)
                    for word in (
                        "timeout",
                        "GPU 0",
                        "GPU 7",
                        "10362",
                        "100",
                        "200",
                        "insufficient free memory",
                        "utilization",
                    )
                )
            else:
                raise AssertionError("accepted persistent occupancy")
            assert sleep.call_count == 30
        print("stress release, idle, external PID, locked recheck and timeout PASS")


def cli(w):
    out = subprocess.check_output(
        [
            ROOT / "kbatctl",
            "candidate",
            "train",
            "--platform",
            "vast",
            "--method",
            "m1",
            "--run",
            "single-test",
            "--store",
            w / "new",
            "--backup",
            w / "pub",
            "--ledger",
            w / "local",
            "--instance",
            "test",
            "--generation",
            "g1",
            "--through",
            "64",
            "--offline-preflight",
            "--timeout-seconds",
            "180",
        ]
    )
    result = json.loads(out)
    assert result["status"] == "OFFLINE_ADMISSION_PASS" and not result["run"]
    assert (w / "new").stat().st_dev == (w / "local").stat().st_dev
    assert not list((w / "new").glob("step-*"))
    print("single device CLI", result["status"], result["gpu"])


def admission(w):
    import importlib.metadata

    def layer_at(dest):
        layer = dest / "runs/research/private"
        pin = dict(
            files={"/original/data/a": digest(b"a"), "/original/runs/b": digest(b"b")}
        )
        for name in pin["files"]:
            target = dest / Path(name).relative_to("/original")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(target.name.encode())
        paths = {n: str(dest / Path(n).relative_to("/original")) for n in pin["files"]}
        write(layer / "reward_pin.json", pin)
        write(layer / "reward-paths.json", paths)
        write(layer / "stress.py", "mock")
        write(
            layer / "protocol.json",
            dict(
                commit="private",
                code={},
                pins={"reward-paths.json": sha(layer / "reward-paths.json")},
            ),
        )
        return layer

    layer = layer_at(w / "private")
    original = ct.read

    def fixture(path):
        if path.name == "native-b-v1.json":
            return dict(pin=sha(layer / "reward_pin.json"))
        return original(path)

    write(w / "runtime/.ready", {})
    a = NS(
        store=w / "one",
        platform="vast",
        ledger=w,
        isd_layer=layer,
        wave=16,
        placement="original",
        host=False,
        pipeline=False,
        fresh_compile_cache=False,
        method="isdpo",
        scope=dict(instance="x", generation="g1"),
    )
    a.store.mkdir()
    ledger = ct.Ledger(w / "control")
    ledger.state = {}

    def prepare(model, folder, signature):
        write(
            folder / f"preflight-{time.time_ns()}.json",
            dict(
                status="PASS",
                restored=True,
                signature=signature,
                commit="unit",
                model=model,
                external_engine=dict(finite=True),
                driver=list(range(8)),
            ),
        )

    def stress(x, *_):
        write(x / "PREFLIGHT.json", dict(status="PASS"))
        return x / "worktree/src/kbat/rawprob.py"

    resources = dict(
        shm_free=128 * ct.GIB,
        headroom=180 * ct.GIB,
        shm_inodes=10000,
        effective_cores=16,
        cgroup=[dict(path="/", limit=256 * ct.GIB)],
    )
    with patch.dict(os.environ), patch.object(ct, "read", side_effect=fixture), patch(
        "src.kbat.baseline.protocol_guard.verify"
    ) as guard, patch.object(
        ct, "hardware", return_value=["card"] * 8
    ) as hw, patch.object(
        preflight, "memory", return_value=resources
    ) as mem, patch.object(
        sys, "prefix", str(w / "runtime/env")
    ), patch.object(
        importlib.metadata, "version", side_effect=core.cfg(core.Q)["env"].get
    ), patch.object(
        runtime_gate, "runtime_files", return_value={"binaries": "base"}
    ) as files, patch.object(
        core, "snapshot", return_value=w
    ), patch.object(
        L.execution, "prepare", side_effect=prepare
    ) as gp, patch.object(
        L, "stress", side_effect=stress
    ) as sd:

        def run(name):
            return L.admit(
                a,
                ledger,
                dict(identity=dict(source="unit", run_id=name)),
                dict(stress=True),
            )[1]

        allocator = {
            "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:128",
            "PYTORCH_NO_CUDA_MEMORY_CACHING": "1",
            "PYTORCH_NO_HIP_MEMORY_CACHING": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "CUDNN_FRONTEND_ATTN_DP_WORKSPACE_LIMIT": "1048576",
        }
        for key in allocator:
            os.environ.pop(key, None)
        assert not run("a")
        proof = next(w.glob("model-*.json"))
        os.utime(proof, (1, 1))
        assert run("a")
        a.store = w / "two"
        a.store.mkdir()
        a.scope["generation"] = "g2"
        a.isd_layer = layer_at(w / "moved")
        assert sha(layer / "reward-paths.json") != sha(
            a.isd_layer / "reward-paths.json"
        )
        assert (
            run("b")
            and gp.call_count == sd.call_count == 1
            and hw.call_count == mem.call_count == 3
        )
        assert guard.call_count == 2
        print(
            "admit cold/resume/new full gate and private stress 1/0/0, live checks 1/1/1"
        )
        moved = w / "moved/data/a"
        moved.write_bytes(b"changed")
        reject(run, "changed")
        moved.unlink()
        moved.symlink_to(w / "private/data/a")
        reject(run, "linked")
        moved.unlink()
        moved.write_bytes(b"a")
        remap = a.isd_layer / "reward-paths.json"
        write(remap, read(layer / remap.name))
        reject(run, "stale")
        reject(ct.reward_binding, a.isd_layer, {remap.name: sha(remap)})
        files.return_value = {"binaries": "changed"}
        a.isd_layer = layer_at(w / "fresh")
        assert not run("b") and gp.call_count == sd.call_count == 2
        proof = next(p for p in w.glob("model-*.json") if p != proof)
        proof.write_bytes(b"{")
        reject(run, "b")
        print("changed runtime revalidated, corrupt proof not reused")

        # Exercise the real admission branch with a baseline ticket, independently
        # of the I layer's rejection of a second stress run in an existing tree.
        a.isd_layer = None
        a.ledger = w / "baseline"
        a.ledger.mkdir(mode=0o700)

        def resume():
            return L.admit(
                a, ledger, dict(identity=dict(source="unit")), dict(stress=False)
            )[1]

        assert not resume() and resume()
        with patch.dict(os.environ, PYTORCH_UNUSED_TEST_LABEL="changed"):
            assert resume()
        before = gp.call_count
        for key, value in allocator.items():
            with patch.dict(os.environ, {key: value}):
                assert not resume() and resume(), key
            assert resume(), key
        assert gp.call_count == before + len(allocator) and sd.call_count == 2
        print(
            "allocator and workspace changes rechecked once each, unrelated label and resume reused"
        )

        a.rollout_order = "original"
        assert resume()
        a.rollout_order = "length"
        assert not resume() and resume()
        a.placement = "weighted"
        assert not resume() and resume()
        a.rollout_order = "original"
        assert not resume() and resume()
        a.placement = "original"
        assert resume()
        print("independent training placement and rollout order tickets")

        a.hybrid, a.placement = True, "weighted"
        assert not resume() and resume()
        count, count_sd = gp.call_count, sd.call_count
        a.isd_layer = layer_at(w / "hybrid")
        assert not run("private") and run("private")
        assert gp.call_count == count and sd.call_count == count_sd + 1
        a.isd_layer = layer_at(w / "hybrid-cold")
        a.fresh_compile_cache = True
        assert not run("fresh")
        assert gp.call_count == count + 1 and sd.call_count == count_sd + 2
        a.hybrid, a.placement, a.isd_layer = False, "original", None
        a.fresh_compile_cache = False
        print("hybrid baseline reusable, private stress mandatory, fresh gate honored")

        cfg = core.cfg(core.Q)
        a.execute = True
        adapter = w / "adapter"
        write(adapter / L.WEIGHT, "v1")
        write(adapter / L.CONFIG, "LoRA")
        doc = dict(
            model=core.Q,
            identity=dict(source="unit", runtime=dict(platform="vast")),
            engine=cfg["eval"],
            base=cfg["base"],
            tokenizer="tok",
            template="template",
            adapter_path=str(adapter),
        )

        def bind():
            doc["files"] = {k: sha(adapter / k) for k in (L.WEIGHT, L.CONFIG)}
            doc["weight_id"] = digest(dict(base=doc["base"], adapter=doc["files"]))

        bind()

        def admit():
            return L.admit_evaluation(a, ledger, doc)

        with patch.object(L, "reserve") as idle:
            count = gp.call_count
            for a.eval_gpus in (1, 2):
                # Neither a training proof nor another width covers this.
                prior = set(a.ledger.glob("model-*.json"))
                assert not admit()
                active_tickets = set(a.ledger.glob("model-*.json")) - prior
                assert admit()
            assert gp.call_count == count + 2 and idle.call_count == 2
            idle.assert_called_with(8)
            a.store = w / "eval-moved"
            a.store.mkdir()
            assert admit()
            # Identify the ticket by its exact CPU-observed creation, not mtime.
            (current,) = active_tickets
            record = read(current)
            record["body"]["proofs"][0]["signature"] = "unrelated"
            record["sha"] = digest(record["body"])
            write(current, record)
            assert not admit() and admit()
            idle.side_effect = ValueError("busy")
            reject(admit)
            idle.side_effect = None
            write(adapter / L.WEIGHT, "v2")
            reject(admit)
            bind()
            assert not admit() and admit()
            with patch.dict(doc, engine={}):
                reject(admit)
            a.fresh_compile_cache = True
            assert not admit()
            a.fresh_compile_cache = False
            with patch.object(ct, "hardware", return_value=["foreign"] * 8):
                reject(admit)
        print(
            "evaluation tickets separated by width and Student; busy, adapter, engine, hardware drift rejected"
        )


def independent_devices(w):
    """Only the chosen Student replicas may be probed, locked or admitted."""
    from src.kbat.baseline import monitor
    from src.kbat.common import commit

    for n in range(1, 9):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES="7,6,5,4,3,2,1,0"):
            assert dynamic.select_devices(n).split(",") == list("76543210")[:n]
    for bad in ("", "4,4", "4,04", "4,", "4,5", "0,1,2,3,4,5,6,7,8"):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=bad):
            reject(dynamic.select_devices, 4 if bad == "4,5" else 1)

    ids = list("4567")
    args = NS(
        store=w / "out",
        ledger=w / "ledger",
        eval_gpus=4,
        execute=True,
        fresh_compile_cache=False,
        model_manifest=w / "model.json",
    )
    args.store.mkdir()
    args.ledger.mkdir(mode=0o700)
    ledger = ct.Ledger(w / "control")
    ledger.state = {}
    cfg = core.cfg(core.Q)
    adapter = w / "student"
    for name in (L.CONFIG, L.WEIGHT):
        write(adapter / name, name)
    files = {k: sha(adapter / k) for k in (L.CONFIG, L.WEIGHT)}
    doc = dict(
        identity=dict(source=commit(), runtime=dict(platform="lab")),
        base=cfg["base"],
        engine=cfg["eval"],
        model=core.Q,
        files=files,
        weight_id=digest(dict(base=cfg["base"], adapter=files)),
        adapter_path=str(adapter),
        tokenizer="tok",
        template="tpl",
    )
    busy = {"0", "1", "2", "3"}

    def query(cmd, **kw):
        assert cmd[0] == "nvidia-smi"
        if "compute_cap" in " ".join(cmd):
            assert "--id=4,5,6,7" in cmd
            return "\n".join(
                f"{i},gpu-{i},NVIDIA RTX 6000 Ada Generation,560.35.03,46068,8.9"
                for i in ids
            )
        if "compute-apps" in " ".join(cmd):
            return "\n".join(f"gpu-{i},100" for i in busy)
        return "\n".join(f"{i},gpu-{i},0,46068,46068,0" for i in range(8))

    def child(card, fn, device, path, fp, training):
        assert card == device and card in ids and not training and path == adapter
        os.environ["CUDA_VISIBLE_DEVICES"] = card
        return NS(
            receive=lambda: dict(
                device=card,
                adapter_sha=fp,
                finite=True,
                training=False,
                max_seqs=32,
                kv_tokens=32000,
                window=cfg["eval"]["engine"]["maxlen"],
            )
        )

    with patch.dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="4,5,6,7",
        KBAT_1024_MODEL=core.Q,
        KBAT_DEVICE_LOCKS=str(w / "locks"),
        NVIDIA_VISIBLE_DEVICES="all",
        SLURM_JOB_GPUS="all",
        SLURM_STEP_GPUS="all",
    ), patch.object(subprocess, "check_output", side_effect=query), patch.object(
        L, "admission_context", return_value=("fixture", "base")
    ), patch.object(
        L.execution, "prepare", side_effect=AssertionError("training gate")
    ), patch.object(
        dynamic, "Child", side_effect=child
    ) as spawn, patch.object(
        dynamic, "shutdown"
    ) as stop, patch.object(
        monitor, "Monitor"
    ) as nv, patch.object(
        time, "sleep"
    ):
        nv.return_value.__enter__.return_value.data = {
            i: dict(uuid=f"gpu-{i}", min_free=5 * ct.GIB) for i in ids
        }
        reject(ct.hardware, "lab")  # Training still requires eight.
        assert not L.admit_evaluation(args, ledger, doc)
        assert os.environ["CUDA_VISIBLE_DEVICES"] == "4,5,6,7"
        assert [c.args[0] for c in spawn.call_args_list] == ids
        assert stop.call_args.kwargs == dict(stop="release")
        assert nv.call_args.args[-1] == ids
        assert {f.stem for f in (w / "locks").glob("gpu-*.lock")} == {
            "gpu-" + i for i in ids
        }
        assert L.admit_evaluation(args, ledger, doc) and spawn.call_count == 4
        busy.add("6")
        reject(L.admit_evaluation, args, ledger, doc)
        busy.remove("6")
        (ticket,) = args.ledger.glob("model-*.json")
        record = read(ticket)
        del record["body"]["engines"]["6"]
        record["sha"] = digest(record["body"])
        write(ticket, record)
        reject(L.admit_evaluation, args, ledger, doc)
    print("PASS selected GPU inventory, locks, Student gate, reuse and drift")


def capacity(w):
    a, b = w / "train", w / "mirror"
    a.mkdir()
    with patch.object(
        ct.shutil, "disk_usage", return_value=NS(free=10 * ct.GIB)
    ), warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for m in L.METHODS:
            assert ct.space(a, b, m, 0, 64, admission=True) > 10 * ct.GIB
            ct.space(a, b, m, 1, 64, admission=False)
        assert sum("capacity forecast" in str(x.message) for x in seen) == 5
    with patch.object(ct.shutil, "disk_usage", return_value=NS(free=0)):
        reject(ct.space, a, b, "m1", 1, 64, admission=False)
    s = dict(verified_head="old", batch=1, last_success=1)
    assert not puller.due(s, dict(batch=4, phase="batch"), "next", 1800)
    assert puller.due(s, dict(batch=5, phase="batch"), "next", 2)
    assert puller.due(s, dict(batch=2, phase="batch"), "next", 1801)
    assert puller.due(s, dict(batch=2, phase="archived"), "next", 2)
    print("capacity planning warning vs actual disk stop, backup 4/1800/terminal PASS")


def transfer(w):
    a, b, d = w / "train", w / "mirror", w / "lab"
    scope = dict(instance="cpu", generation="g1")
    job = Trainer("m1", "test", "cpu", a, Offline((a, b), scope=scope))
    job.run(1)
    ident = job.ident
    c = dict(
        mode="local",
        format="unified-v1",
        run="test",
        **scope,
        source=str(b),
        identity=digest([scope, ident]),
    )
    d.mkdir(mode=0o700)
    assert puller.pull(c, d)["verified"] == 1
    ledger = ct.Ledger(w / "authority")
    ledger.open(a, scope, ident, None, None)
    ledger.signed(read(b / "index.json"), "train")
    ledger.begin("train")
    Trainer("m1", "test", "cpu", a, Offline((a, b), scope=scope)).run(2, True)
    assert puller.pull(c, d)["verified"] == 1
    assert puller.pull(c, d, force=True)["verified"] == 2
    assert ct.space(a, b, "m1", 2, 2, admission=True) == 0
    doc = read(b / "index.json")
    head, point = doc["manifest"]["head"], doc["point"]
    new = dict(instance="new", generation="g2")

    def restored(path):
        unified_archive.recover(
            c, d, NS(action="restore", local=False, point=point, write=True, dest=path)
        )
        return path

    root = restored(w / "new")
    reject(ledger.open, root, new, ident, head, None)
    reject(ledger.open, root, scope, ident, head, point)
    ledger.open(root, new, ident, head, point)
    assert ledger.state["batch"] == 2 and not ledger.state["pending"]
    reject(ledger.open, a, scope, ident, head, None)
    lost = ct.Ledger(w / "new-authority")
    dest = restored(w / "loss")
    reject(lost.open, dest, new, ident, head, point)
    reject(lost.open, dest, new, ident, head, point, gap=1)
    lost.open(dest, new, ident, head, point, gap=4)
    assert lost.state["gap"]["verified"] == 2 and not lost.state["gap"]["zero_loss"]
    assert len(list(dest.glob("recovery-gap-*.json"))) == 1
    assert Trainer("m1", "test", "cpu", dest, Offline()).run(3, True)["cursor"] == 3
    assert read(dest / "step-003/commit.json")["parent"] == head
    print(
        "N2 verified 2 vs pending 1, old writer rejected, explicit loss recovery 2 -> 3"
    )


def schedulers(w):
    from src.kbat.evaluation import runner

    cache = NS(path=w / "cache.db")
    doc = dict(engine={"key": "e"})
    jobs = [("k", dict(cap=8192))]
    for width in (1, 2):
        seen = []

        def gate():
            seen.append("gate")

        def stop(*args):
            seen.append("single" if width == 1 else "multi")
            raise OSError("before CUDA")

        with patch.dict(
            os.environ, CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"
        ), patch.object(runner, "generate", side_effect=stop) as single, patch.object(
            dynamic, "reserve", side_effect=stop
        ) as multi:
            reject(dynamic.dispatch, cache, doc, jobs, width, gate)
            assert seen == ["gate", "single" if width == 1 else "multi"]
            assert single.called == (width == 1) and multi.called == (width == 2)
            assert os.environ["CUDA_VISIBLE_DEVICES"] == ("0" if width == 1 else "0,1")
            if width == 1:
                assert single.call_args.args[2] == [("k", doc["engine"], jobs[0][1])]


def requests(w):
    keys = [digest(i) for i in range(2)]
    tasks = [
        dict(key=k, id="q", scorer="s", bench="b", draw=i, request=dict(seed=i))
        for i, k in enumerate(keys)
    ]
    write(w / "targets", dict(q={}))
    doc = dict(identity=dict(runtime=dict(platform="lab")), method_id="m")
    ledger = ct.Ledger(w / "progress")
    ledger.state = dict(pending=None)
    args = NS(store=w, through_slots=None, eval_gpus=2, execute=True)

    def empty(_):
        cache = Cache.__new__(Cache)
        cache.live, cache.records, cache.conflicts, cache.path = (
            {},
            {},
            set(),
            w / "test.sqlite",
        )
        return NS(cache=cache, existing=lambda *a: None)

    def fail(cache, *a):
        if disp.call_count == 2:
            cache.register(keys[:1], "unified-1")
        raise OSError("interrupted")

    with patch.object(L, "requests", return_value=tasks), patch.object(
        core, "asset", return_value=w / "targets"
    ), patch.object(live, "Live", side_effect=empty), patch.object(
        L, "prepare_attempt"
    ), patch.object(
        dynamic, "dispatch", side_effect=fail
    ) as disp:
        for n in (0, 1):
            reject(L.dispatch_evaluation, args, doc, ledger)
            assert evaluation.issued(ledger.state, keys) == set(keys[:n])
        reject(L.dispatch_evaluation, args, doc, ledger)
        assert disp.call_count == 2
    print("N1 pre-claim retry allowed, partial registration lost from Live blocked")


def archive(w):
    root = w / "root"
    scope = dict(instance="unit", generation="old")
    ident = dict(
        backend_identity="unified_cuda/1", method="m1", runtime=dict(platform="lab")
    )
    names = []
    head = None
    for i in range(1, 65):
        folder = f"step-{i:03}/"
        p = root / folder / "state.pt"
        write(p, i)
        rec = dict(
            identity=ident,
            parent=head,
            cursor=i,
            sha=sha(p),
            transaction=digest({}),
            evidence={},
        )
        write(root / folder / "commit.json", rec)
        head = digest(rec)
        names.extend(folder + k for k in ("state.pt", "commit.json"))
    model = dict(suite="level1")
    a = root / "online/step-065" / L.WEIGHT
    write(a, 1)
    evaluation.finalize(root, model, head)
    d = root / "evaluation"
    write(d / "rows.json", [])
    write(d / "report.json", {})
    write(
        d / "manifest.json",
        dict(
            model=digest(model),
            keys=digest([]),
            views=0,
            suite="level1",
            cache=digest([]),
            result_manifest=sha(d / "rows.json"),
            report_manifest=sha(d / "report.json"),
        ),
    )
    manifest = dict(identity=ident, head=head, generation=64, objects=names)
    old = replica.replicate(root, w / "old", manifest, scope=scope, final=True)
    led = ct.Ledger(w / "l")
    led.state = dict(batch=64, scope=scope, pending=None)
    led.signed(old, "eval")
    new = scope | dict(generation="new")
    led.state["scope"] = new
    args = NS(store=root, backup=w / "new", scope=new, suite="level1", through=64)
    log = NS(n=64, parent=head, export=lambda: manifest)
    pkt = dict(
        identity=ident,
        transaction=dict(adapter=sha(a)),
        optimizer_updates=42,
        version="v",
    )
    with patch.object(L, "handoff", return_value=model), patch.object(
        L, "seal", return_value=model
    ), patch.object(scoring_client, "diagnostics"), patch.object(
        L, "requests", return_value=[]
    ), patch.object(
        L, "dispatch_evaluation", side_effect=AssertionError
    ):
        for _ in range(2):
            assert not L.resume_prefix(
                args,
                dict(identity=ident, stress=False, config=dict(arm="m")),
                log,
                pkt,
                led,
            )["run"]
            current = read(args.backup / "index.json")
            assert current["phase"] == "archived" and current["files"] == old["files"]
        write(d / "rows.json", [1])
        reject(
            L.resume_prefix,
            args,
            dict(identity=ident, stress=False, config=dict(arm="m")),
            log,
            pkt,
            led,
        )
    print("N3 archived -> new archived twice, all three files, changed rows rejected")


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    for fn in (
        admission,
        independent_devices,
        stress_release,
        schedulers,
        requests,
        capacity,
        transfer,
        archive,
        cli,
    ):
        with tempfile.TemporaryDirectory() as folder:
            fn(Path(folder))
    assert not torch.cuda.is_initialized()
