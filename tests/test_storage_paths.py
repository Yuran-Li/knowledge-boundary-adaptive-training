from pathlib import Path
import os, tempfile, unittest, subprocess
from unittest.mock import patch
from research import layout, views, journal as j
from src.kbat.common import ROOT, digest


class Paths(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.repo = self.base / "repo"
        subprocess.run(["git", "init", "-q", self.repo], check=True)
        (self.repo / ".gitignore").write_bytes((ROOT / ".gitignore").read_bytes())
        self.a = self.base / "outside"

    def test_layout(self):
        self.assertEqual(layout.base("lab", self.a), self.a)
        with patch.dict(os.environ, KBAT_DEPLOY_ROOT=str(self.a)):
            self.assertEqual(layout.base("vast"), self.a)
        a = layout.paths(self.a, "sample", "g1")
        self.assertEqual(a["store"], self.a / "runs/sample/g1/train")
        self.assertEqual(a["backup"], self.a / "backup/runs/sample/g1")
        self.assertEqual(
            layout.paths(self.a, "sample", "g1", "two")["store"], a["store"]
        )
        self.assertNotEqual(
            layout.paths(self.a, "sample", "g1", "two")["attempt"], a["attempt"]
        )
        for kind in ("dev", "validation"):
            self.assertIn(
                kind, layout.paths(self.a, "sample", kind=kind)["store"].parts
            )
        with self.assertRaises(ValueError):
            layout.paths(self.a, "../run")
        self.assertFalse(self.a.exists())

    def test_init(self):
        for _ in range(2):
            views.init(self.repo, self.a)
        self.assertEqual((self.repo / "ckpt").resolve(), self.a / "views/ckpt")
        self.assertEqual(
            subprocess.check_output(
                ["git", "-C", self.repo, "status", "--porcelain"]
            ).strip(),
            b"?? .gitignore",
        )
        with self.assertRaises(ValueError):
            views.init(self.repo, self.repo / "loop")

    def test_conflict(self):
        (self.repo / "logs").mkdir()
        with self.assertRaises(ValueError):
            views.init(self.repo, self.a)
        self.assertFalse((self.repo / "ckpt").exists())

    def test_symlink(self):
        (self.repo / "results").symlink_to(self.repo / "results")
        with self.assertRaises(ValueError):
            views.init(self.repo, self.a)

    def test_aliases(self):
        vault = self.base / "vault"
        top = digest("point")
        j.put(vault / "VERIFIED", dict(point=top))
        h = digest(b"state")
        j.mkdir(vault / "objects")
        q = vault / "objects" / h
        q.write_bytes(b"state")
        files = {
            k: [h, 5]
            for k in (
                "train/state-064.pt",
                "train/final/adapter_model.safetensors",
                "log/console-001.txt",
                "results/REPORT.md",
            )
        }
        paths = set()
        for model, method in [("qwen", "m1"), ("qwen", "isdpo"), ("other", "m1")]:
            ident = dict(model=model, method=method, run="abc", total=64)
            with patch.object(views, "native", return_value=(ident, files)):
                for _ in range(2):
                    rel = views.expose(self.a, vault, top, "test")
                    paths.add(rel)
                    self.assertTrue(
                        (self.a / "views/ckpt" / rel / "final/state-064.pt").samefile(q)
                    )
                    self.assertIn(
                        "results/REPORT.md",
                        (self.a / "views/results" / rel / "objects.csv").read_text(),
                    )
        self.assertEqual(len(paths), 3)
        self.assertEqual(q.stat().st_nlink, 1)

    def test_control_paths(self):
        from research import control

        with patch.dict(os.environ, KBAT_ARTIFACTS_ROOT=str(self.a)):
            native = control.parse(
                ["train", "--instance", "local", "--generation", "g1"]
            )
            self.assertEqual(native.store, self.a / "runs/records")
            self.assertEqual(native.export_root, self.a / "backup/runs")
            self.assertEqual(
                control.parse(["smoke"]).store, self.a / "validation/records"
            )
        native = control.parse(
            [
                "train",
                "--platform",
                "vast",
                "--root",
                str(self.a),
                "--instance",
                "host",
                "--generation",
                "g1",
            ]
        )
        self.assertEqual(native.store, self.a / "runs/records")
        self.assertEqual(native.export_root, self.a / "backup/runs")
        explicit = self.base / "other"
        self.assertEqual(
            control.parse(["train", "--store", str(explicit)]).store, explicit
        )
        with patch.object(control, "BASE", self.repo):
            old = self.repo / "runs/records"
            old.mkdir(parents=True)
            self.assertEqual(control.parse(["status", "old"]).store, old)
        self.assertFalse(self.a.exists())

    def test_history_chain(self):
        v = self.base / "vault"
        top = digest("top")
        j.put(v / "VERIFIED", dict(point=top))
        i = dict(
            scope="formal", model="qwen3-4b", method="isdpo-kbat", run="r", total=64
        )
        h = digest(b"adapter")
        k = digest(b"state")
        rows = [
            dict(phase="batch", identity=i, files={"train/state-064.pt": [k, 5]}),
            dict(
                phase="archived",
                identity=i,
                inflight=[],
                files={"train/final/adapter_model.safetensors": [h, 7]},
            ),
        ]
        j.mkdir(v / "objects")
        (v / "objects" / k).write_bytes(b"state")
        (v / "objects" / h).write_bytes(b"adapter")
        with patch.object(j, "chain", return_value=[0, 1]), patch.object(
            j, "loadpoint", side_effect=lambda vault, key: rows[0 if key == 0 else 1]
        ):
            rel = views.expose(self.a, v, top, "label")
            self.assertEqual(
                (
                    self.a / "views/ckpt" / rel / "final/adapter_model.safetensors"
                ).read_bytes(),
                b"adapter",
            )
            rows[0]["identity"] = i | dict(run="other")
            self.assertRaises(ValueError, views.native, v, top)
