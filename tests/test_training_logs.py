"""Offline append, supervisor, read-only pull and verified navigation tests."""

import os
import tempfile
import unittest
import subprocess
from pathlib import Path
from unittest.mock import patch

from research import training_logs as logs, journal as j, puller, views, unified_archive
from src.kbat.common import digest, ROOT


class Streams(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.source = self.base / "mirror"
        self.d = self.base / "vault"
        self.scope = dict(instance="unit", generation="g2")
        self.ident = dict(
            run_id="example",
            method="grpo",
            source="a" * 40,
            runtime=dict(training_logs=1, telemetry=True, epochs=2),
        )
        self.c = dict(
            **self.scope,
            run="example",
            mode="local",
            source=str(self.source),
            format="unified-v1",
            identity=digest([self.scope, self.ident]),
        )
        self.log = self.base / "train.log"
        self.log.write_bytes(b"batch1\n")
        self.event = dict(start_ns=1, identity=self.ident, scope=self.scope)
        self.paths = {"train.log": self.log}
        self.folder = self.d / "training-logs"

    def publish(self):
        logs.publish(self.source, self.c["identity"], self.paths, self.event)

    def read(self):
        return logs.receive(self.c, self.d)

    def test_append_rotate_resume_corruption(self):
        self.publish()
        self.assertEqual(self.read()[1], 7)
        self.assertEqual(self.read()[1], 0)
        with self.log.open("ab") as f:
            f.write(b"suffix")
        self.publish()
        key = digest(b"suffix")
        (self.folder / "partial" / key).write_bytes(b"suf")
        self.assertEqual(self.read()[1], 3)
        rot = self.log.rename(self.log.with_suffix(".log.1"))
        self.paths["train.log.1"] = rot
        self.log.write_bytes(b"next")
        self.publish()
        self.assertEqual(self.read()[1], 4)
        self.log.write_bytes(b"truncate and regrow")
        self.event = dict(self.event, start_ns=2, resume=True)
        self.publish()
        doc, size = self.read()
        self.assertEqual(size, len(b"truncate and regrow"))
        self.assertEqual(len(doc["attempts"]), 2)
        self.assertEqual(
            {p.read_bytes() for p in (self.folder / "files").rglob("train.log")},
            {b"batch1\nsuffix", b"next", b"truncate and regrow"},
        )
        (self.folder / "objects" / key).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.read()

    def test_incomplete_network_retry(self):
        self.publish()
        original = puller.receive

        def interrupt(c, pairs, limit):
            if pairs[0][0] != logs.INDEX:
                pairs[0][1].write_bytes(b"bat")
                raise ConnectionError
            return original(c, pairs, limit)

        with (
            patch.object(puller, "receive", interrupt),
            self.assertRaises(ConnectionError),
        ):
            self.read()
        self.assertFalse((self.folder / "index.json").exists())
        self.assertEqual(self.read()[1], 4)

    def test_identity_and_paths(self):
        self.publish()
        with self.assertRaises(ValueError):
            logs.receive(dict(self.c, identity=digest(2)), self.d)
        self.assertFalse(logs.allowed("training-logs/../state.pt"))
        self.assertTrue(logs.allowed("training-logs/objects/" + digest(1)))
        self.paths["../secret"] = self.log
        with self.assertRaises(ValueError):
            self.publish()
        self.paths = {"train.log": self.base / "link"}
        (self.base / "link").symlink_to(self.log)
        with self.assertRaises(ValueError):
            self.publish()

    def test_supervisor_registration(self):
        # Real system Python, subreaper and fork. No CUDA, model or training.
        script = """
import sys,os,tempfile
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,os.getcwd())
from src.kbat.unified.supervision import supervise
from research import training_logs as logs
root=Path(sys.argv[1])
def fake():
    args=SimpleNamespace(platform='lab',scope=dict(instance='unit',generation='g2'),run='example',
                work_kind='runs',backup=root/'mirror',store=root/'store',work_root=root,resume=False,through=1)
    with logs.register(args,dict(identity=dict(run_id='example',method='grpo',source='a'*40,
            runtime=dict(training_logs=1,telemetry=True,epochs=2)),config=dict(seed=42))):
        print('hello',flush=True)
with tempfile.TemporaryFile() as fd:
    sys.exit(supervise(fake,15,fd.fileno()))
"""
        p = subprocess.run(
            ["/usr/bin/python3", "-IB", "-c", script, self.base],
            cwd=ROOT,
            capture_output=True,
            timeout=25,
        )
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertTrue((self.source / logs.INDEX).exists(), p.stderr)
        doc, _ = self.read()
        self.assertEqual(doc["attempts"][0]["result"]["exit"], 0)
        self.assertIn(b"hello", (self.folder / "files/train.log").read_bytes())

    def test_trained_without_evaluation_and_bad_head(self):
        key = digest("trained")
        head = digest("chain")
        j.put(self.d / "VERIFIED", dict(point=key, batch=128))
        j.put(
            self.d / "status",
            dict(
                training_logs=True,
                identity=self.c["identity"],
                head=key,
                verified_head=key,
                observed=128,
                batch=128,
                observed_at=10**10,
            ),
        )
        doc = dict(
            manifest=dict(head=head, identity=self.ident, generation=128),
            phase="trained",
            scope=self.scope,
        )
        assets = self.base / "assets"
        self.paths["telemetry/events-13.jsonl"] = self.base / "event"
        self.paths["telemetry/events-13.jsonl"].write_bytes(b"{}\n")
        for ext in ("json", "jsonl"):
            path = self.base / ("nvml-candidate-42." + ext)
            path.write_bytes(b"{}\n")
            self.paths["telemetry/" + path.name] = path
        with (
            patch.object(unified_archive, "index", return_value=doc),
            patch.object(views, "init"),
            patch.object(views, "expose") as expose,
            patch.dict(os.environ, KBAT_ARTIFACTS_ROOT=str(assets)),
        ):
            self.publish()
            self.assertEqual(logs.sync(self.c, self.d, key)["state"], "PENDING")
            self.event.update(
                end_ns=2,
                head=digest("other"),
                phase="trained",
                result=dict(exit=0),
                batch=128,
            )
            self.publish()
            self.assertEqual(logs.sync(self.c, self.d, key)["state"], "PENDING")
            self.event.update(start_ns=3, end_ns=4, head=head)
            self.publish()
            result = logs.sync(self.c, self.d, key)
            self.assertEqual(result["state"], "TRAINING_VERIFIED")
            self.assertTrue(
                (
                    assets / "views/logs" / result["view"] / "training/train.log"
                ).is_file()
            )
            expose.assert_called_once()
            j.put(self.folder / "progress.json", result)
            status = puller.status(self.d, self.c)
            self.assertEqual(status["training_archive"], "TRAINING_VERIFIED")
            self.assertEqual(status["terminal"], "ARCHIVE_PENDING")
            self.assertEqual(
                logs.verify_local(self.c, self.d, key), "TRAINING_VERIFIED"
            )
            (self.folder / "files/train.log").write_bytes(b"tamper")
            with self.assertRaises(ValueError):
                logs.verify_local(self.c, self.d, key)

    def test_native_console_and_nvml(self):
        a = self.base / "attempt"
        i = dict(scope="formal", run="native", method="m1")
        j.put(
            a / "request.json",
            dict(
                continuity=dict(identity=i, export=str(self.source)),
                token=a.name,
                name="native",
                method="m1",
                model="qwen3-4b",
                checkout=str(self.base),
            ),
        )
        (a / "console.log").write_text("worker\n")
        (a / "nvml-train-77.jsonl").write_text("[]\n")
        j.put(self.source / "HEAD", dict(point=digest("head")))
        logs.native_snapshot(a, 12, True)
        self.c["identity"] = digest(i)
        doc, n = self.read()
        self.assertEqual(doc["attempts"][0]["head"], digest("head"))
        self.assertEqual(n, 10)
        self.assertEqual(
            set(doc["files"]), {"train.log", "telemetry/nvml-train-77.jsonl"}
        )

    def test_profiles(self):
        from src.kbat.unified.launch import profile
        from types import SimpleNamespace

        for width in (4, 8):
            args = SimpleNamespace(
                telemetry=False,
                scope=self.scope,
                wave=16,
                placement="weighted",
                host=False,
                pipeline=False,
                hybrid=width == 8,
                epochs=2,
            )
            rt = profile(args)
            self.assertEqual(rt["logical"], width)
            self.assertTrue(rt["telemetry"] and rt["training_logs"])
            args.scope = None
            self.assertFalse(profile(args)["telemetry"])

    def test_views_trained_then_archived(self):
        import io, torch
        from src.kbat.unified import retention

        assets = self.base / "assets"
        i = dict(self.ident, backend_identity="unified_cpu/1")
        m = dict(generation=128, identity=i)
        m["objects"] = retention.objects(m)
        files = {}
        sizes = {}

        def add(name, content):
            h = digest(content)
            path = j.obj(self.d, h)
            j.mkdir(path.parent)
            if not path.exists():
                path.write_bytes(content)
            sizes[h] = len(content)
            files[name] = h

        for name in m["objects"]:
            add(name, b"fixture")
        out = io.BytesIO()
        torch.save(dict(identity=i, history=[dict(losses=[0.1])] * 128), out)
        add("step-128/state.pt", out.getvalue())
        for epoch in [65, 129]:
            for name in (
                "model.json",
                "adapter_model.safetensors",
                "adapter_config.json",
            ):
                add(f"online/step-{epoch:03}/{name}", name.encode())
        for phase in ("trained", "archived"):
            if phase == "archived":
                add("evaluation/report.json", b"{}")
            seal = digest([m, files])
            key = digest([self.scope, seal, sizes, phase])
            doc = dict(
                manifest=m,
                files=files,
                sizes=sizes,
                point=key,
                phase=phase,
                scope=self.scope,
                seal=seal,
            )
            j.put(self.d / "indexes" / key, doc)
            j.put(self.d / "VERIFIED", dict(point=key))
            rel = views.expose(assets, self.d, key, None, automatic=True)
            self.assertEqual(
                len(
                    j.parse((assets / "views/logs" / rel / "history.json").read_bytes())
                ),
                128,
            )
            for path in (
                "epoch-001/adapter_model.safetensors",
                "epoch-002/adapter_model.safetensors",
                "final/state.pt",
            ):
                self.assertTrue((assets / "views/ckpt" / rel / path).is_symlink())
        self.assertTrue(
            (assets / "views/results" / rel / "evaluation/report.json").is_file()
        )
