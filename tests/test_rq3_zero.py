"""Offline publication of synthetic Zero events through the existing Lab log path."""
import tempfile
import unittest
from pathlib import Path

from research import training_logs
from research.rq3_zero.code import telemetry
from src.kbat.common import digest


class ZeroLogs(unittest.TestCase):
    def test_local_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store, mirror, vault = root / "store", root / "mirror", root / "vault"
            log = root / "train.log"
            log.write_text("fixture\n")
            scope = dict(instance="unit", generation="g1")
            ident = dict(run_id="zero-unit", method="F4", source="a" * 40,
                         runtime=dict(training_logs=1, telemetry=True))
            event = dict(start_ns=1, identity=ident, scope=scope)
            ticket = dict(target=str(mirror), store=str(store), log=str(log), event=event)
            config = dict(**scope, run=ident["run_id"], mode="local", source=str(mirror),
                          format="unified-v1", identity=digest([scope, ident]))
            telemetry.enable(store / "telemetry")
            self.addCleanup(telemetry.enable, None)
            self.addCleanup(telemetry.step, None)
            for i in (1, 2):
                telemetry.step(i)
                telemetry.event("zero_update", arm="F4", updates=i)
                training_logs.snapshot(ticket)
                doc, added = training_logs.receive(config, vault)
                self.assertGreater(added, 0)
                self.assertEqual(len(doc["files"]), 2)
                self.assertEqual(training_logs.receive(config, vault)[1], 0)
            files = vault / "training-logs/files"
            self.assertEqual((files / log.name).read_bytes(), log.read_bytes())
            events, = (store / "telemetry").glob("events-*.jsonl")
            archived = files / "telemetry" / events.name
            self.assertEqual(archived.read_bytes(), events.read_bytes())
