"""No systemd, journal, real job, accelerator or background process."""
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

FILE = (Path(__file__).resolve().parents[1] / "experiments/numina15_boundary_r2"
        / "guidance_learning_pilot/phase6a_guidance_credit/recovery/guard.py")
spec = importlib.util.spec_from_file_location("d2_guard", FILE)
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


class Guard(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        temp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        tree = temp/"runs/sample/workspace"
        root = self.root = tree/"experiments/r2/pilot/d2"
        log = root/"logs"
        for d in (log, root/"tests", root/"formal/D", root/"recovery"):
            d.mkdir(parents=True)
        (tree/".git").touch()
        self.unit = "kbat-d2-test.service"
        stack.enter_context(patch.multiple(g, ROOT=root, LOG=log, STATE=log/"recovery.json",
                                           HOLD=root/"recovery/PAUSE", UNIT=self.unit))
        self.command = stack.enter_context(patch.object(g, "command", side_effect=AssertionError))
        stack.enter_context(patch.dict(os.environ, {k: "fixture" for k in g.ENV_KEYS}))
        os.environ.update(KBAT_HISTORY=str(temp/"history"), KBAT_RUNS=str(temp/"runs"),
                          KBAT_ROOT=str(tree), KBAT_RUN_DIR=str(tree))
        old = temp/"history/experiments/numina15_boundary_r2/guidance_learning_pilot/phase5a_kbat"
        old.mkdir(parents=True)
        (old/"freeze.json").write_text("{}")
        for f in ("run5.py", "trainer5.py", "reproduce.sh", "launch_eval.sh", "protocol.json",
                  "cohort_seal.json", "tests/cpu.json", "r1_opsd.jsonl", "config.yaml",
                  "c2_cache_sha.json", "run.lock"):
            (root/f).write_text("{}")
        g.write(root/"frozen_code.json", {"trainer5.py": g.hashfile(root/"trainer5.py")})
        self.receipt = tree.parent/"run.json"
        g.write(self.receipt, dict(arm="D2", run_id="sample", dirty=False, workspace="workspace",
                                   config_sha256=g.hashfile(root/"config.yaml"), commit="abc"))
        self.state = dict(seal=g.seal(), unit=self.unit, progress=g.progress(), attempts=0, total=0,
                          reason="gpu_memory", invocation="a"*32, next_try=0, offsets={}, since=0,
                          last={"event": "attached"})

    def test_identity(self):
        self.command.side_effect = ["abc\n", ""]
        self.assertRegex(g.identity(), r"^kbat-d2-[0-9a-f]{24}\.service$")
        g.write(self.receipt, dict(arm="C", run_id="sample"))
        with self.assertRaises(ValueError):
            g.identity()
        with self.assertRaises(ValueError):
            g.check_live(dict(WorkingDirectory="other"))

    def test_classification(self):
        failed = "Failed with result 'exit-code'"
        for msg, expected in [("CUDA out of memory", "gpu_memory"), ("NCCL timeout", "distributed"),
                              ("AssertionError CUDA out of memory", "integrity_or_code"),
                              ("nonfinite", "integrity_or_code"), ("unknown", "unknown")]:
            self.assertEqual(g.classify({"test": msg}, failed), expected)
        self.assertEqual(g.classify({}, "Stopped "+failed), "stopped")
        self.assertEqual(g.classify({"test": "CUDA out of memory"}, ""), "unconfirmed_exit")

    def test_retry_invariants(self):
        with patch.object(g, "identity", return_value=self.unit):
            g.safe_to_resume(self.state)
            for change in (dict(attempts=3), dict(total=12), dict(reason="unknown"),
                           dict(unit="other"), dict(progress=[1,0,0,0,0])):
                with self.assertRaises(ValueError):
                    g.safe_to_resume(dict(self.state, **change))
            with (self.root/"run.lock").open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with self.assertRaisesRegex(ValueError, "lock"):
                    g.safe_to_resume(self.state)
            (self.root/"trainer5.py").write_text("changed")
            with self.assertRaisesRegex(ValueError, "hash"):
                g.safe_to_resume(self.state)

    def test_missing_checkpoint_and_invalid_receipt(self):
        with patch.object(g, "identity", return_value=self.unit):
            (self.root/"formal/D/periodic-1.pt").touch()
            with self.assertRaisesRegex(ValueError, "latest.pt"):
                g.safe_to_resume(self.state)
            (self.root/"formal/D/latest.pt").touch()
            g.write(self.root/"tests/gpu.json", {"passed": False})
            with self.assertRaisesRegex(ValueError, "smoke"):
                g.safe_to_resume(self.state)

    def test_hold_and_complete(self):
        for path in (g.HOLD, self.root/"completion.json"):
            path.touch()
            g.loop()
            path.unlink()
        self.command.assert_not_called()

    def test_recover_once_mock_only(self):
        g.write(g.STATE, self.state)
        down = dict(ActiveState="inactive", LoadState="not-found")
        def simulated_start(state):
            self.assertEqual(state["total"], 1)
            g.HOLD.touch()
        with patch.object(g, "unit", return_value=down), patch.object(g, "identity", return_value=self.unit), \
             patch.object(g, "journal", return_value="Failed with result 'exit-code'"), \
             patch.object(g, "evidence", return_value={"test": "CUDA out of memory"}), \
             patch.object(g, "DELAYS", (0, 0, 0)), patch.object(g.time, "sleep"), \
             patch.object(g, "launch", side_effect=simulated_start) as start, contextlib.redirect_stdout(io.StringIO()):
            g.loop()
            start.assert_called_once()
        self.assertEqual(json.loads(g.STATE.read_text())["last"]["event"], "stopped")
        self.command.assert_not_called()

    def test_command_allowlist(self):
        self.command.side_effect = None
        self.command.return_value = ""
        g.launch({})
        args = self.command.call_args.args
        self.assertIn("--unit="+self.unit, args)
        self.assertEqual(args[-3:], ("/bin/bash", str(self.root/"reproduce.sh"), "full"))
        self.assertFalse(any("TOKEN" in s or "API_KEY" in s for s in args))


if __name__ == "__main__":
    unittest.main()
