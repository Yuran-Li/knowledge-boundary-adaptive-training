"""CPU only. Fabricated fixtures never leave TemporaryDirectory."""

import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from research import accept, journal, records, runtime_policy as p, runtime_gate as gate
from research import runtime_backup as backup, source
from src.kbat.common import digest

G = p.GIB
IDS = list("01234567")


def probes():
    return dict(
        shm=dict(kind="shm", allocated=72 * G, bytes=72 * G, workers=2),
        gpu=dict(devices=8, stack="cu124", ipc=True),
        nccl=dict(ranks=8, all_reduce=36),
    )


def report():
    return dict(
        status="CAPACITY_ONLY",
        device_queries=True,
        memory=dict(
            cgroup=[{}],
            headroom=160 * G,
            shm_free=100 * G,
            shm_inodes=100,
            effective_cores=12,
        ),
        cards={
            i: dict(
                uuid="uuid" + i,
                pci="pci" + i,
                model="L40S",
                total=46068,
                free=46000,
                driver="550",
                compute="8.9",
            )
            for i in IDS
        },
        software={"torch": "pin"},
        toolchain={"nccl": "pin"},
        port=29537,
        topology="topo",
        train=IDS[:4],
        rollout=IDS[4:],
        binding="legacy",
    )


class Runtime(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.ctrl = self.root / "stage0c"
        self.ctrl.mkdir()
        self.directory = self.ctrl / "capabilities"
        self.path = self.directory / "capability.json"
        self.review = self.ctrl / "runtime-review.json"
        self.policy = dict(
            schema=p.SCHEMA,
            instance="machine",
            container="container",
            review="unit",
            ttl_days=7,
            gate_sha=p.gate_sha(),
            growth_gib=0,
            permit_probes=True,
        )
        self.now = [2000000.0, 9000.0]
        self.probe = Mock(side_effect=probes)
        self.serial = 0
        self.r = report()
        self.host = dict(
            boot="boot",
            init="1",
            mount="ipc",
            runtime="runtime",
            quota=12,
            namespaces="namespace",
            tools="test",
            cpus=[1, 2],
        )

    def key(self):
        return p.capability(self.r, self.host, self.policy)

    def release(self, run, capacity, status="SUCCEEDED"):
        p.publish(run / "capacity.json", capacity)
        p.publish(run / "released.json", capacity["cards"])
        p.publish(
            run / "status.json",
            dict(status=status, token=run.name, ended=self.now[0], children_clean=True),
        )

    def launch(self, status="SUCCEEDED", visible=True):
        self.serial += 1
        run = self.root / str(self.serial)
        run.mkdir()
        d = p.admit(
            self.directory,
            run,
            self.policy,
            lambda: (self.key(), visible),
            self.probe,
            now=lambda: self.now.copy(),
        )
        self.release(run, dict(self.r, runtime_admission=d), status)
        return d["decision"]

    def test_disabled_default_and_approval(self):
        self.assertIsNone(p.reviewed(self.root))
        p.publish(self.review, self.policy)
        self.assertEqual(p.reviewed(self.root), self.policy)
        for change in (
            dict(ttl_days=0),
            dict(ttl_days=True),
            dict(ttl_days=15),
            dict(gate_sha="different"),
            dict(permit_probes=False),
            dict(instance=""),
            dict(growth_gib=-3),
        ):
            p.publish(self.review, self.policy | change)
            with self.assertRaises(ValueError):
                p.reviewed(self.root)
        p.publish(self.review, self.policy)
        self.review.chmod(0o644)
        with self.assertRaises(ValueError):
            p.reviewed(self.root)

    def test_identity_and_science_separation(self):
        self.assertEqual(self.launch(), "full-check")
        for i, method in enumerate(records.METHODS):
            self.r.update(
                method=method,
                model="different",
                run=str(i),
                output=str(i),
                operation="eval",
                resume=True,
                identity="new-asset",
                binding="new",
            )
            self.r["cards"]["1"]["free"] -= 1
            self.assertEqual(self.launch(), "hit")
        self.assertEqual(self.probe.call_count, 1)
        for target, fields in [
            (self.host, self.host.copy()),
            (self.policy, ["instance", "container", "gate_sha"]),
            (self.r, ["topology", "port", "toolchain", "software"]),
            (self.r["cards"]["0"], ["uuid", "pci", "driver", "model", "compute"]),
        ]:
            for k in fields:
                with self.subTest(field=k):
                    target[k] = str(target[k]) + "changed"
                    self.assertEqual(self.launch(), "full-check")
        self.r["train"].reverse()
        with self.assertRaises(ValueError):
            self.launch()

    def test_absolute_ttl_and_two_clocks(self):
        self.launch()
        self.policy["ttl_days"] = 14
        self.now = [v + 7 * 86400 - 1 for v in self.now]
        self.assertEqual(self.launch(), "hit")
        self.now = [v + 1 for v in self.now]
        self.assertEqual(self.launch(), "full-check")
        self.now[0] += 30
        self.assertEqual(self.launch(), "full-check")
        self.now[1] -= 10
        self.assertEqual(self.launch(), "full-check")
        self.now = [v + 14 * 86400 for v in self.now]
        self.assertEqual(self.launch(), "full-check")
        for x in (float("nan"), -1, None, True):
            with self.assertRaises(ValueError):
                p.age([x, 1], [10, 10])

    def test_corruption_missing_and_failed_supervisor(self):
        self.launch()
        for invalid in (b"{", b'{"body":null}', b"{}"):
            self.path.write_bytes(invalid)
            self.assertEqual(self.launch(), "full-check")
        doc = p.guarded(self.path)
        doc["body"]["results"]["shm"]["bytes"] = 1
        p.publish(self.path, doc)
        self.assertEqual(self.launch(), "full-check")
        self.path.unlink()
        self.assertEqual(self.launch("FAILED"), "full-check")
        self.assertEqual(self.launch("PAUSED"), "full-check")
        self.assertEqual(self.launch(), "hit")
        p.publish(
            self.root / str(self.serial) / "released.json", {"0": {"uuid": "foreign"}}
        )
        self.assertEqual(self.launch(), "full-check")
        self.assertEqual(self.launch(visible=False), "full-check")
        self.assertEqual(self.launch(), "full-check")

    def test_probe_failure_and_interrupted_qualification(self):
        self.launch()
        self.host["boot"] = "restart"
        self.probe.side_effect = RuntimeError("NCCL error")
        with self.assertRaises(RuntimeError):
            self.launch()
        self.assertEqual(p.guarded(self.path)["state"], "CHECKING")
        self.host["boot"] = "boot"
        self.probe.side_effect = probes
        self.assertEqual(self.launch(), "full-check")
        observations = iter([("A", True), ("B", True)])
        with self.assertRaises(ValueError):
            p.admit(
                self.directory,
                self.root,
                self.policy,
                lambda: next(observations),
                probes,
            )
        for k in p.PROBES:
            results = probes()
            results.pop(k)
            with self.assertRaises(ValueError):
                p.verify_results(results)

    def test_validate_rechecks_git_and_reuses_only_unchanged_cpu_work(self):
        from contextlib import ExitStack

        root = self.root
        for d in ("tmp", "v2-cpu", "kit"):
            (root / d).mkdir()
        p.publish(self.review, self.policy)
        p.publish(root / ".stage1-cpu.json", {})
        (root / "kit/SHA256SUMS").write_text("synthetic")
        tree = {"a.py": "1", "docs/index.md": "d1"}
        state = dict(commit="a" * 40, content="tree1", dirty=False)
        calls = []

        def verify(argv, **kwargs):
            calls.append(argv)
            journal.put(
                Path(argv[-1]) / "evidence.json",
                dict(plans=dict.fromkeys(records.METHODS)),
            )

        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ))
            stack.enter_context(patch.object(sys, "prefix", str(root / "runtime/env")))
            for module, k, output in (
                (accept, "kitcheck", None),
                (source, "check_tools", None),
                (source, "compatible", "fixed"),
                (accept, "capability", "AVX2"),
                (accept, "fixed_receipt", {}),
                (accept, "check_profile", {}),
                (accept.sp, "check_output", b"{}"),
                (gate, "runtime_files", {"files": 1}),
            ):
                stack.enter_context(patch.object(module, k, return_value=output))
            stack.enter_context(
                patch.object(
                    accept, "dependency_scopes", side_effect=lambda _: p.scopes(tree)
                )
            )
            stack.enter_context(
                patch.object(source, "inspect", side_effect=lambda: state.copy())
            )
            stack.enter_context(patch.object(accept.sp, "run", side_effect=verify))

            def validate():
                return accept.validate(root, root / "kit")

            a = validate()
            self.assertIsNone(a["component_origin"])
            self.assertEqual(a["sha256"], validate()["sha256"])
            state.update(commit="b" * 40, content="tree2")
            tree["docs/index.md"] = "d2"
            b = validate()
            self.assertEqual(b["component_origin"]["source"], a["source"])
            self.assertEqual(b["source"], state)
            self.assertEqual(len(calls), 1)
            state.update(commit="c" * 40, content="tree3")
            tree["a.py"] = "2"
            self.assertIsNone(validate()["component_origin"])
            self.assertEqual(len(calls), 2)
            self.assertEqual(p.file_sha(Path(a["evidence"])), a["sha256"])

    def test_cpu_scope_and_origin(self):
        tree = {
            "docs/index.md": "old",
            "src/kbat/grpo.py": "loss",
            "research/job.py": "job",
            "research/deploy.py": "deploy",
            "portable/hardware.py": "hw",
        }
        self.assertEqual(
            set(p.scopes(tree)),
            {"docs", "execution", "deployment", "hardware", "science"},
        )
        prior = dict(
            source="abc",
            components={"x": 1},
            component_origin=None,
            cpu_runtime=2,
            cpu_reference=1,
            revision=3,
            dependency_scopes=p.scopes(tree),
        )
        origin = dict(source="abc", components=digest(prior["components"]))
        for name in (*tree, "unknown.py"):
            self.assertEqual(
                accept.reusable_components(
                    prior, p.scopes(tree | {name: "new"}), 1, 2, 3, origin
                ),
                name == "docs/index.md",
            )
        for k in (
            "component_origin",
            "source",
            "cpu_reference",
            "cpu_runtime",
            "revision",
            "components",
        ):
            self.assertFalse(
                accept.reusable_components(
                    prior | {k: "changed"}, p.scopes(tree), 1, 2, 3, origin
                )
            )

    def test_git_cpu_proof_and_scope(self):
        state = dict(commit="a" * 40, content="tree", dirty=False)
        doc = dict(
            source=state,
            status="CPU_PASS",
            components=dict(plans=dict.fromkeys(records.METHODS)),
        )
        f = self.root / "tmp/verified.json"
        journal.put(f, doc)
        journal.put(
            self.root / "v2-cpu" / (state["commit"] + ".json"),
            dict(path=str(f), sha256=p.file_sha(f)),
        )
        self.assertEqual(accept.current_cpu(self.root, state), doc)
        with self.assertRaises(ValueError):
            accept.current_cpu(self.root, state | dict(content="changed"))
        f.write_bytes(b"{}")
        with self.assertRaises(ValueError):
            accept.current_cpu(self.root, state)

    def test_live_thresholds(self):
        p.live(self.r, 8, 200 * G, 0, True)
        for k, v in (
            ("headroom", 104 * G - 1),
            ("shm_free", 96 * G - 1),
            ("shm_inodes", 32),
            ("cgroup", []),
        ):
            with self.assertRaises(ValueError):
                p.live(
                    dict(self.r, memory=self.r["memory"] | {k: v}), 8, 300 * G, 0, True
                )
        for cores, space, floor in ((7, 200, 0), (8, 199, 0), (8, 250, 251)):
            with self.assertRaises(ValueError):
                p.live(self.r, cores, space * G, floor, True)
        self.r["cards"]["0"]["free"] = 10000
        with self.assertRaises(ValueError):
            p.live(self.r, 8, 300 * G, 0, True)

    def test_legacy_probe_and_used_memory(self):
        epoch = gate.check_epoch(self.root)
        journal.put(self.ctrl / "checks/nccl.json", dict(status="PENDING"))
        self.assertNotEqual(epoch, gate.check_epoch(self.root))
        rows = "\n".join("uuid" + i + ", 0" for i in IDS)
        with patch.object(gate.sp, "check_output", return_value=rows):
            gate.check_used(self.r["cards"])
        for s in ("512", "N/A", "-1"):
            with patch.object(
                gate.sp, "check_output", return_value=rows.replace(", 0", ", " + s)
            ), self.assertRaises(ValueError):
                gate.check_used(self.r["cards"])

    def test_health_visibility_and_errors(self):
        ecc = "\n".join("uuid" + i + ", 0, 0" for i in IDS)
        for lines, log, out in (
            (ecc, "[    0.000000] boot", True),
            (ecc, "[ 10.00] unknown", False),
            (ecc.replace(", 0", ", N/A"), "[0.00] boot", False),
            (ecc, PermissionError(), False),
        ):
            with patch.object(gate.sp, "check_output", side_effect=[lines, log]):
                self.assertIs(gate.hardware_health(self.r["cards"]), out)
        for lines, log in ((ecc, "NVRM: Xid"), (ecc.replace(", 0", ", 1"), "ok")):
            with patch.object(
                gate.sp, "check_output", side_effect=[lines, log]
            ), self.assertRaises(ValueError):
                gate.hardware_health(self.r["cards"])

    def test_process_lock(self):
        with p.exclusive(self.directory):
            child = subprocess.run(
                [
                    sys.executable,
                    "-IB",
                    "-c",
                    """import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from research import runtime_policy as p
try:
    with p.exclusive(Path(sys.argv[2])): sys.exit(1)
except BlockingIOError: sys.exit(0)
""",
                    BASE,
                    self.directory,
                ],
                timeout=12,
            )
            self.assertEqual(child.returncode, 0)
        with p.exclusive(self.directory):
            pass

    def test_backup_and_growth(self):
        p.publish(self.review, self.policy)
        export = self.root / "export"
        vault = self.root / "vault"
        identity = dict(instance="machine", run="trial", generation="g1")
        sha = digest(identity)
        t = dict(identity=identity, identity_sha=sha, export=str(export))
        opts = dict(formal=True, continuity=t, method="isdpo", output=str(self.root))
        journal.put(export / "IDENTITY", dict(identity=identity, expected=sha))
        journal.put(
            vault / "daemon.json",
            dict(state="RUNNING", pid=os.getpid(), at=time.time()),
        )
        journal.put(vault / "control", "unpause")
        config = dict(identity, mode="sftp", source=str(export), identity=sha)
        self.assertEqual(gate.space(opts, 0), 360)
        with self.assertRaises(ValueError):
            gate.backup_ready(self.root, opts)
        with patch.object(
            backup.puller, "settings", return_value=(config, vault)
        ), patch.object(
            backup.puller, "meta", return_value=(export / "IDENTITY").read_bytes()
        ), patch.object(
            backup.shutil, "disk_usage", return_value=SimpleNamespace(free=500 * G)
        ):
            observation = backup.observe(None)
            journal.put(vault / "control", "pause")
            with self.assertRaises(ValueError):
                backup.observe(None)
        backup.receive(self.root, observation)
        gate.backup_ready(self.root, opts)
        with self.assertRaises(ValueError):
            backup.receive(self.root, observation | {"sent": time.time() - 61})
        backup.receive(self.root, observation | {"identity": "other"})
        with self.assertRaises(ValueError):
            gate.backup_ready(self.root, opts)

    @patch.object(gate, "check_used", return_value=None)
    def test_actual_gate_flow_with_mock_hardware(self, _used):
        p.publish(self.review, self.policy)
        out = self.root / "smoke"
        kit = self.root / "kit"
        (out / "evidence").mkdir(parents=True)
        (self.ctrl / "checks").mkdir()
        hw = SimpleNamespace(
            __file__=str(kit / "portable/hardware.py"),
            preflight=Mock(return_value=self.r),
            inventory=Mock(return_value=self.r["cards"]),
            need=Mock(),
        )
        with patch.object(
            gate.socket, "gethostname", return_value="isolated-fixture"
        ), patch.object(
            gate,
            "file_sha",
            side_effect=lambda f: (
                source.ADA_KIT
                if f.name == "SHA256SUMS"
                else (
                    source.PROBE_TOOLS[source.ADA_TOOLS]
                    if f.name == "PACKAGE.sha256"
                    else p.file_sha(f)
                )
            ),
        ), patch.object(
            gate, "context", return_value=self.host
        ), patch.object(
            gate, "hardware_health", return_value=True
        ), patch.object(
            gate, "memory", return_value=self.r["memory"]
        ), patch.object(
            gate.shutil, "disk_usage", return_value=SimpleNamespace(free=500 * G)
        ), patch.object(
            gate, "requalify", return_value=probes()
        ) as full:
            gate.smoke_start(self.root, out, kit / "portable", self.r)
            for k, detail in probes().items():
                stage = out / "runs" / k
                journal.put(stage / "capacity.json", self.r)
                journal.put(stage / "gate.json", detail)
                journal.put(
                    self.ctrl / "checks" / (k + ".json"),
                    dict(time=time.time(), detail=detail),
                )
                journal.put(
                    out / "evidence" / k / "result.json",
                    dict(
                        attempt=str(stage),
                        stage=k,
                        status="SUCCEEDED",
                        returncode=0,
                        children_clean=True,
                        released=True,
                    ),
                )

            def dispatch(n, smoke=False, **kw):
                attempt = self.root / n
                attempt.mkdir()
                p.publish(
                    attempt / "runtime-cpu.json",
                    dict(review=digest(self.policy), files=self.host["runtime"]),
                )
                opts = dict(
                    confirmed=True,
                    integrated=True,
                    platform="vast",
                    token=n,
                    ids=IDS,
                    port=29537,
                    gate_kit=str(kit),
                    assets=str(self.root / "assets"),
                    output=str(out if smoke else attempt),
                    action="smoke" if smoke else "formal",
                    formal=not smoke,
                    **kw
                )
                with patch.dict(os.environ, KBAT_STAGE0C_JOB=n):
                    capacity = gate.gate(self.root, attempt, opts, hw, p.publish)
                self.release(attempt, capacity)
                return capacity["runtime_admission"]["decision"]

            self.assertEqual(dispatch("s", True), "current-smoke")
            self.assertEqual(dispatch("m1", method="m1", operation="train"), "hit")
            self.assertEqual(dispatch("m2", method="m1-f", resume=True), "hit")
            self.assertEqual(dispatch("m3", method="grpo", operation="eval"), "hit")
            self.assertEqual(full.call_count, 0)
            self.assertEqual(hw.preflight.call_count, 4)
            lock = self.root / "assets/runs/locks/gpu-2.lock"
            with lock.open("a") as fd:
                fcntl.flock(fd, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    dispatch("contended")
            hw.inventory.side_effect = ValueError("existing compute processes")
            with self.assertRaises(ValueError):
                dispatch("busy")
            hw.inventory.side_effect = None
            self.assertEqual(dispatch("retry"), "full-check")
            self.assertEqual(full.call_count, 1)
            marker = self.ctrl / "checks/nccl.json"
            p.publish(marker, dict(p.guarded(marker), status="PENDING"))
            self.assertEqual(dispatch("changed-check"), "full-check")
            self.assertEqual(
                dispatch("second", True, split="second"), "split-original-only"
            )
            self.assertEqual(dispatch("after"), "full-check")
            p.publish(
                out / "evidence/gpu/result.json",
                dict(attempt=str(out / "runs/gpu"), status="FAILED"),
            )
            with self.assertRaises(ValueError):
                dispatch("bad", True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
