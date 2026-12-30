import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from research import journal as j, puller as p
from src.kbat.common import digest


class Lifecycle(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.cfg = self.root / "config"
        self.c = dict(
            mode="local",
            source=str(self.root / "source"),
            run="r",
            instance="i",
            generation="g1",
            identity=digest("id"),
            vault=str(self.root / "lab"),
        )
        j.put(self.cfg, self.c)
        self.d = p.settings(self.cfg)[1]
        self.key = digest("point")
        self.result = dict(point=self.key, terminal="LAB_VERIFIED")
        self.s = dict(
            head=self.key,
            verified_head=self.key,
            science_head=self.key,
            phase="archived",
            observed=64,
            batch=64,
            remaining=0,
            identity=self.c["identity"],
        )
        self.manifest = dict(
            phase="archived", inflight=[], identity=dict(scope="formal")
        )
        j.mkdir(self.d / "partial")
        j.put(self.d / "status", self.s)
        j.put(self.d / "control", "unpause")
        for name in ["STAGED", "VERIFIED"]:
            j.put(self.d / name, dict(point=self.key))

    def test_incomplete(self):
        for fields in [
            dict(phase=q) for q in ("batch", "paused", "exit", "trained", "evaluation")
        ] + [
            dict(last_error="network"),
            dict(remaining=1),
            dict(batch=63),
            dict(head=digest("new")),
            dict(identity=digest("new-generation")),
            dict(science_head=digest("prior")),
        ]:
            j.put(self.d / "status", self.s | fields)
            self.assertIsNone(p.sealed(self.c, self.d, self.result))
        j.put(self.d / "status", self.s)
        self.assertIsNone(p.sealed(self.c, self.d, dict(terminal="ARCHIVE_PENDING")))
        (self.d / "partial" / "pending").touch()
        self.assertIsNone(p.sealed(self.c, self.d, self.result))

    def test_terminal(self):
        with patch.object(p, "pull", return_value=self.result) as poll, patch.object(
            p, "observe", return_value=(self.key, self.manifest)
        ), patch.object(j, "loadpoint", return_value=self.manifest), patch.object(
            p, "meta", return_value=j.encode(self.key)
        ):
            p.service(self.cfg, "daemon")
            poll.assert_called_once()
        self.assertEqual(j.get(self.d / "daemon.json")["reason"], "ARCHIVED")
        self.assertEqual(j.pointer(self.d), self.key)
        with j.locked(self.d / "daemon.lock"), j.locked(self.d / "pull.lock"):
            self.assertEqual(j.get(self.d / "daemon.json")["state"], "STOPPED")

    def test_wrong_terminal(self):
        with patch.object(p, "observe", return_value=(digest("new"), self.manifest)):
            with self.assertRaises(ValueError):
                p.sealed(self.c, self.d, self.result)
        with patch.object(
            p,
            "observe",
            return_value=(self.key, self.manifest | dict(identity=dict(scope="split"))),
        ):
            self.assertIsNone(p.sealed(self.c, self.d, self.result))

    def test_failure(self):
        with patch.object(p, "pull", side_effect=KeyboardInterrupt), self.assertRaises(
            KeyboardInterrupt
        ):
            p.service(self.cfg, "daemon")
        self.assertEqual(j.get(self.d / "daemon.json")["state"], "FAILED")
