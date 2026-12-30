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

    def test_unified_terminal_requires_confirmed_delivery(self):
        from research import unified_archive as archive

        c = self.c | dict(format="unified-v1", receipt=dict())
        self.assertIsNone(p.sealed(c, self.d, self.result))
        j.put(
            self.d / "status",
            self.s | dict(receipt_head=self.key, batch=128, observed=128),
        )
        head = dict(phase="archived", point=self.key, manifest=dict(generation=128))
        with patch.object(p, "settings", return_value=(c, self.d)), patch.object(
            p, "pull", return_value=self.result
        ) as poll, patch.object(p, "meta", return_value=j.encode(head)), patch.object(
            archive, "validate", return_value=head
        ), patch.object(
            archive, "index", return_value=head
        ):
            p.service(self.cfg, "daemon")
            poll.assert_called_once()
        record = j.get(self.d / "daemon.json")
        self.assertEqual(
            (record["state"], record["reason"], record["point"]),
            ("STOPPED", "ARCHIVED", self.key),
        )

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


class Interrupt(unittest.TestCase):
    setUp = Lifecycle.setUp

    def exercise(self, operation):
        import threading

        started = threading.Event()

        def loop(*args):
            started.set()
            operation()
            return {}

        with patch.object(p, "pull", loop):
            t = threading.Thread(target=p.service, args=(self.cfg, "daemon"))
            t.start()
            self.assertTrue(started.wait(3))
            start = time.monotonic()
            p.service(self.cfg, "stop")
            t.join(4)
            self.assertFalse(t.is_alive())
            print(self._testMethodName, round(time.monotonic() - start, 3), "seconds")
            self.assertEqual(j.get(self.d / "daemon.json")["reason"], "USER_STOP")
            self.assertEqual(j.pointer(self.d), self.key)

    def test_idle(self):
        self.exercise(lambda: None)

    def test_retry(self):
        self.exercise(lambda: (_ for _ in ()).throw(ConnectionError("offline")))

    def test_scan(self):
        def scan():
            while True:
                j.file(self.d / "status")

        self.exercise(scan)

    def test_sha(self):
        path = self.root / "hash"
        path.write_bytes(b"a" * (2 << 20))

        def hashing():
            while True:
                j.sha(path)

        self.exercise(hashing)
        with j.interruptible(lambda: True), self.assertRaises(j.StopRequested):
            j.sha(path)

    def test_partial(self):
        f = self.root / "source" / "x"
        f.parent.mkdir()
        f.write_bytes(b"b" * (3 << 20))
        dest = self.d / "partial" / "x"
        counter = iter([False, False, True])
        with j.interruptible(lambda: next(counter, True)), self.assertRaises(
            j.StopRequested
        ):
            p.receive(self.c, [("x", dest)], 4 << 20)
        self.assertTrue(0 < dest.stat().st_size < f.stat().st_size)
        self.assertEqual(j.pointer(self.d), self.key)
        p.receive(self.c, [("x", dest)], 4 << 20)
        self.assertEqual(j.sha(f), j.sha(dest))

    def test_atomic(self):
        def commit():
            j.put(self.d / "atomic", {"ok": True})
            time.sleep(0.12)
            j.boundary()
            self.fail("entered next operation")

        self.exercise(commit)
        self.assertTrue(j.get(self.d / "atomic")["ok"])

    def test_sftp_poll(self):
        from unittest.mock import MagicMock
        import subprocess

        proc = MagicMock()
        proc.communicate.side_effect = subprocess.TimeoutExpired("sftp", 0.5)
        proc.poll.return_value = None
        proc.pid = 123
        flags = iter([False, False, True])
        with patch.object(p, "ssh", return_value=[]), patch.object(
            p.sp, "Popen", return_value=proc
        ), patch.object(p.os, "killpg") as term, j.interruptible(
            lambda: next(flags)
        ), self.assertRaises(
            j.StopRequested
        ):
            p.sftp(self.c, ["get x"], 1000)
        term.assert_called_once_with(proc.pid, p.signal.SIGTERM)
        proc.wait.assert_called_once()
