"""Small fixtures only. Never load weights, start a trainer or open a live vault."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import os, tempfile, unittest
import torch
from research import journal as j, puller, unified_archive as archive
from research.checkpoints import manage, context
from src.kbat.common import digest, read, sha
from src.kbat.unified import replica, retention as r
from src.kbat.unified.state import Journal


class Window(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "train"
        self.target = self.base / "mirror"
        self.cfg = self.base / "config"
        self.opts = dict(run="one", store=self.root, backup=self.target)
        self.docs = []

    def start(self, mode="rolling", width=4, **opts):
        scope = dict(instance="host", generation="g2")
        rt = dict(logical=width)
        if width == 8:
            rt.update(hybrid="resident-kv-v1", train=8, rollout=8, placement="weighted")
        if mode:
            rt["checkpoint"] = r.policy(dict(policy=mode, **opts))
        self.ident = dict(
            run_id="one",
            backend_identity="unified_cpu/1",
            method="isdpo-kbat",
            runtime=rt,
            runtime_identity=digest(rt),
        )
        self.root.mkdir()
        (self.root / ".launch").touch()
        j.put(self.root / ".publication", dict(target=str(self.target), scope=scope))
        self.scope = scope

    def advance(self, val=None, lab=False, shared=False):
        n = len(self.docs) + 1
        with Journal(self.root, self.ident) as log:
            log.load(n > 1)
            version = digest(n)
            a = self.root / r.weight(n)
            a.parent.mkdir(parents=True)
            a.write_bytes(b"same" if shared else version.encode())
            pkt = dict(
                identity=self.ident,
                cursor=n,
                version=version,
                transaction=dict(after=version, adapter=sha(a)),
                student=torch.tensor([n]),
                ema=torch.tensor([n + 0.5]),
                optimizer_updates=n,
                history=[dict(N=1)] * n,
                rng=dict(logical=list(range(self.ident["runtime"]["logical"]))),
            )
            log.commit(pkt)
            if val is not None:
                j.put(
                    self.root / f"validation-{n:03}.json",
                    dict(
                        step=n,
                        config=digest(r.config(self.ident)["best"]),
                        identity=digest(self.ident),
                        student=version,
                        value=val,
                    ),
                )
            m = log.export()
            doc = replica.replicate(self.root, self.target, m, scope=self.scope)
        self.docs.append(doc)
        if lab:
            if not self.cfg.exists():
                j.put(
                    self.cfg,
                    dict(
                        **context(doc),
                        format="unified-v1",
                        mode="local",
                        source=str(self.target),
                        vault=str(self.base / "lab"),
                    ),
                )
                self.c, self.d = puller.settings(self.cfg)
            puller.pull(self.c, self.d, force=True)
        return doc["point"]

    def test_log_sideband_does_not_retransfer_a_checkpoint(self):
        from research import training_logs, views
        self.start(mode="full", width=8)
        self.ident["runtime"]["training_logs"] = 1
        self.ident["runtime_identity"] = digest(self.ident["runtime"])
        with patch.object(views, "init"), patch.dict(os.environ, KBAT_ARTIFACTS_ROOT=str(self.base / "assets")):
            key = self.advance(lab=True)
            self.assertEqual(j.pointer(self.d), key)
            log = self.base / "train.log"
            event = dict(start_ns=1, identity=self.ident, scope=self.scope)
            for value in [b"first", b"first plus", b"first plus"]:
                log.write_bytes(value)
                training_logs.publish(self.target, self.c["identity"], {"train.log":log},event)
                out = puller.pull(self.c,self.d)
                self.assertEqual(j.pointer(self.d), key)
                self.assertEqual(out["tensor_bytes"],0)
                self.assertEqual(out["training_archive"],"PENDING")
                self.assertEqual((self.d / "training-logs/files/train.log").read_bytes(),value)
            self.assertEqual(out["log_sync"]["payload"],0)

    def test_rolling(self):
        self.start(local_only=True)
        for i in range(4):
            key = self.advance()
        snap = lambda: {
            p: (p.stat().st_mtime_ns, sha(p))
            for p in self.base.rglob("*")
            if p.is_file()
        }
        pre = snap()
        plan = manage(**self.opts)
        self.assertEqual(pre, snap())
        self.assertEqual(sorted(plan["protected"].values()), [3, 4])
        self.assertEqual(manage(**self.opts, apply=key)["removed"], 8)
        self.assertEqual(manage(**self.opts, apply=key)["removed"], 0)
        self.assertTrue((self.root / r.weight(4)).exists())
        self.advance()
        self.root.rename(self.base / "offline")
        for i in (3, 4):
            dest = self.base / str(i)
            replica.restore(self.target, dest, point=digest(self.docs[i - 1]))
            with Journal(dest, self.ident) as log:
                self.assertEqual(log.load(True)["cursor"], i)
            self.assertEqual(len(list(dest.rglob("commit.json"))), i)
            self.assertFalse((dest / r.state(1)).exists())

    def test_milestone(self):
        self.start(
            "milestone",
            local_only=True,
            every=3,
            steps=[1],
            best=dict(
                split="validation",
                metric="err",
                direction="min",
                dataset_sha256=digest("val"),
            ),
        )
        for x in (7, 1, 3, 4, None, 9):
            key = self.advance(x)
        manage(**self.opts, apply=key)
        self.assertEqual(self.docs[-1]["manifest"]["retention"]["best"]["step"], 2)
        self.assertEqual(
            [i for i in range(1, 7) if (self.root / r.weight(i)).exists()],
            [1, 2, 3, 5, 6],
        )
        self.assertFalse((self.root / r.state(3)).exists())

    def test_marked_full(self):
        self.start("milestone", local_only=True, steps=[1], weights_only=False)
        for i in range(4):
            key = self.advance()
        manage(**self.opts, apply=key)
        self.assertTrue((self.root / r.state(1)).exists())

    def test_legacy(self):
        self.start(None)
        self.advance()
        k = self.advance()
        self.assertNotIn("retention", self.docs[-1]["manifest"])
        self.assertRaises(ValueError, manage, **self.opts, apply=k)

    def test_full(self):
        self.start("full")
        for i in range(4):
            self.advance()
        self.assertEqual(len(self.docs[-1]["manifest"]["objects"]), 8)
        self.assertEqual(manage(**self.opts)["removed"], 0)

    def test_isolated(self):
        self.start(local_only=True)
        old = self.advance()
        self.advance()
        key = self.advance()
        self.assertRaises(ValueError, manage, **self.opts, apply=old)
        self.assertRaises(
            ValueError, manage, **(self.opts | dict(run="two")), apply=key
        )
        with Journal(self.root, self.ident):
            self.assertRaises(BlockingIOError, manage, **self.opts, apply=key)
        with (self.root / r.state(1)).open("rb"):
            self.assertRaises(ValueError, manage, **self.opts, apply=key)
        os.link(self.root / r.state(1), self.base / "alias")
        self.assertRaises(ValueError, manage, **self.opts, apply=key)

    def test_crash(self):
        self.start(local_only=True)
        for i in range(4):
            key = self.advance()
        original = Path.unlink

        def fail(p, *a, **k):
            if p == self.target / r.state(1):
                raise OSError("interrupted")
            return original(p, *a, **k)

        with patch.object(Path, "unlink", fail):
            self.assertRaises(OSError, manage, **self.opts, apply=key)
        manage(**self.opts, apply=key)
        self.assertTrue((self.root / r.state(3)).exists())

    def test_shared(self):
        self.start(local_only=True)
        for i in range(4):
            key = self.advance(shared=True)
        manage(**self.opts, apply=key)
        self.assertTrue((self.root / r.weight(1)).exists())

    def test_damaged(self):
        self.start(local_only=True)
        for i in range(4):
            key = self.advance()
        (self.target / r.state(4)).write_bytes(b"bad")
        self.assertRaises(ValueError, manage, **self.opts, apply=key)
        self.assertTrue((self.root / r.state(1)).exists())

    def test_policy(self):
        for d in [
            dict(keep_last=0),
            dict(best=dict(split="test")),
            dict(every=8),
            dict(keep_last=True),
        ]:
            self.assertRaises(ValueError, r.policy, dict(policy="rolling", **d))

    def test_topology(self):
        self.start(width=8, local_only=True)
        self.advance()
        self.advance()
        dest = self.base / "restart"
        replica.restore(self.target, dest)
        with Journal(dest, self.ident) as log:
            self.assertEqual(log.load(True)["rng"]["logical"], list(range(8)))

    def test_offline(self):
        self.start()
        for i in range(3):
            key = self.advance()
        self.assertRaises(ValueError, manage, **self.opts, apply=key)
        self.assertRaises(
            OSError, manage, **self.opts, apply=key, ack=self.base / "no-network"
        )
        self.assertTrue((self.root / r.state(1)).exists())

    def test_lab(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        key = Ed25519PrivateKey.generate()
        secret = self.base / "test-only"
        secret.write_bytes(key.private_bytes_raw())
        secret.chmod(0o600)
        self.start(
            lab_public_key=key.public_key().public_bytes_raw().hex(),
            lab_keep_last=2,
            keep_last=1,
        )
        for i in range(4):
            point = self.advance(lab=True)
        opts = dict(run="one", config=self.cfg)
        ack = self.base / "receipt"
        j.put(ack, manage(**opts, sign=secret))
        (self.d / "partial" / "input").touch()
        self.assertRaises(ValueError, manage, **opts, apply=point)
        (self.d / "partial" / "input").unlink()
        manage(**self.opts, apply=point, ack=ack)
        manage(**opts, apply=point)
        self.assertFalse((self.root / r.state(3)).exists())
        self.assertFalse(
            (self.d / "objects" / self.docs[0]["files"][r.state(1)]).exists()
        )
        for n in (3, 4):
            req = SimpleNamespace(
                point=self.docs[n - 1]["point"],
                action="restore",
                local=False,
                write=True,
                dest=self.base / f"restore{n}",
            )
            self.assertTrue(archive.recover(self.c, self.d, req)["verified"])
        self.assertTrue((self.base / "restore3/.historical").exists())
        p = self.advance()
        self.assertRaises(ValueError, manage, **self.opts, apply=p, ack=ack)

    def test_online_local_commit(self):
        from research.checkpoints import after_commit

        self.start(local_only=True, collect_on_commit=True)
        for i in range(1, 6):
            point = self.advance()
            with Journal(self.root, self.ident) as log:
                log.load(True)
                result = after_commit(log, self.target, point)
                self.assertEqual(result["removed"], 4 if i > 2 else 0)
        self.assertEqual(len(list(self.root.glob("step-*/state.pt"))), 2)
        self.assertRaises(
            ValueError,
            puller.pull,
            dict(
                **context(self.docs[-1]),
                format="unified-v1",
                mode="local",
                source=str(self.target),
            ),
            self.base / "lab",
        )

    def test_online_verified_prefix(self):
        from research.checkpoints import after_commit
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        key = Ed25519PrivateKey.generate()
        path = self.base / "fixture"
        path.write_bytes(key.private_bytes_raw())
        path.chmod(0o600)
        self.start(
            lab_public_key=key.public_key().public_bytes_raw().hex(),
            collect_on_commit=True,
        )
        self.advance(lab=True)
        self.advance()
        self.advance(lab=True)
        ack = manage("one", config=self.cfg, sign=path)
        self.advance()
        point = self.advance()
        with Journal(self.root, self.ident) as log:
            log.load(True)
            self.assertEqual(after_commit(log, self.target, point)["removed"], 0)
            j.put(self.root / ".lab-retention-ack", ack)
            self.assertEqual(after_commit(log, self.target, point)["removed"], 8)
            for i in (3, 4, 5):
                self.assertTrue((self.root / r.state(i)).exists())
            self.assertEqual(after_commit(log, self.target, point)["removed"], 0)
            j.put(self.root / ".lab-retention-ack", ack | dict(signature="00" * 64))
            with self.assertWarns(UserWarning):
                self.assertEqual(
                    after_commit(log, self.target, point)["reason"], "deferred"
                )

    def test_final_and_best(self):
        self.start(
            "milestone",
            every=8,
            best=dict(
                split="validation",
                metric="accuracy",
                direction="max",
                dataset_sha256=digest("held-out"),
            ),
        )
        a = r.selection(self.ident, 64, {"3": 0.9, "2": 0.9, "19": 0.6})
        self.assertEqual(a["best"]["step"], 2)
        self.assertEqual(a["states"], [64])
        self.assertEqual(a["adapters"], [2, *range(8, 65, 8)])
        self.assertRaises(ValueError, r.selection, self.ident, 64, {})
        self.assertRaises(ValueError, r.selection, self.ident, 64, {"1": float("nan")})

    def test_projection_tamper(self):
        self.start(local_only=True)
        self.advance()
        self.advance()
        m = self.docs[-1]["manifest"]
        m["retention"]["states"] = []
        self.assertRaises(ValueError, r.objects, m)
        m["identity"]["runtime"]["checkpoint"]["keep_last"] = 1
        self.assertRaises(ValueError, r.config, m["identity"])

    def test_partial_publish(self):
        self.start(local_only=True)
        for i in range(3):
            point = self.advance()
        with patch.object(j, "put", side_effect=OSError("disk full")):
            self.assertRaises(OSError, manage, **self.opts, apply=point)
        self.assertTrue((self.root / r.state(1)).exists())
        (self.root / ".pending-fake").mkdir()
        self.assertRaises(ValueError, manage, **self.opts, apply=point)

    def test_signed_delivery(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.exceptions import InvalidSignature
        from research import checkpoints as cp

        key = Ed25519PrivateKey.generate()
        secret = self.base / "sign"
        secret.write_bytes(key.private_bytes_raw())
        secret.chmod(0o600)
        self.start(
            width=8,
            lab_public_key=key.public_key().public_bytes_raw().hex(),
            collect_on_commit=True,
        )
        self.advance(lab=True)
        self.advance(lab=True)
        old = manage("one", config=self.cfg, sign=secret)
        self.advance(lab=True)
        proof = manage("one", config=self.cfg, sign=secret)
        receive = lambda x: cp.receive("one", self.root, self.target, x)
        self.assertRaises(InvalidSignature, receive, dict(proof, signature="00" * 64))
        self.assertRaises(
            ValueError, cp.receive, "other", self.root, self.target, proof
        )
        for fields in [
            dict(issued=0),
            dict(verified=[proof["body"]["point"]]),
            dict(identity=digest("g3")),
            dict(point=digest("fork")),
        ]:
            body = proof["body"] | fields
            self.assertRaises(
                ValueError,
                receive,
                dict(body=body, signature=key.sign(j.encode(body)).hex()),
            )
        self.assertFalse((self.root / ".lab-retention-ack").exists())
        c = self.c | dict(receipt=dict(sign=str(secret), collect_lab=True))
        with patch.object(cp, "reply_command", return_value=[]), patch.object(
            puller, "exchange", side_effect=ConnectionError
        ):
            self.assertRaises(ConnectionError, puller.pull, c, self.d)
        self.assertTrue((self.root / r.state(1)).is_file())

        def route(cmd, payload, *args, **kw):
            return j.encode(receive(j.parse(payload)))

        with patch.object(cp, "reply_command", return_value=[]), patch.object(
            puller, "exchange", side_effect=route
        ) as send:
            for _ in range(2):
                s = puller.pull(c, self.d)
                self.assertEqual(s["receipt_head"], proof["body"]["point"])
                self.assertEqual(s["payload"], 0)
            self.assertEqual(send.call_count, 1)
        self.assertEqual(s["receipt"]["removed"], 4)
        self.assertEqual(s["receipt"]["lab_removed"], 2)
        self.assertRaises(ValueError, receive, old)
        for i in (2, 3):
            dest = self.base / f"point-{i}"
            archive.recover(
                self.c,
                self.d,
                SimpleNamespace(
                    action="restore",
                    point=self.docs[i - 1]["point"],
                    local=False,
                    write=True,
                    dest=dest,
                ),
            )
            with Journal(dest, self.ident) as log:
                self.assertEqual(len(log.load(True)["rng"]["logical"]), 8)

    def test_all_widths_and_policies(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from research import checkpoints as cp

        original = self.base
        for width in (4, 8):
            for mode in ("full", "milestone", "rolling"):
                self.base = original / f"{mode}{width}"
                self.base.mkdir()
                self.root, self.target, self.cfg = (
                    self.base / "train",
                    self.base / "pub",
                    self.base / "cfg",
                )
                self.docs = []
                key = Ed25519PrivateKey.generate()
                secret = self.base / "sign"
                secret.write_bytes(key.private_bytes_raw())
                secret.chmod(0o600)
                opts = {} if mode == "full" else dict(collect_on_commit=True)
                if mode == "milestone":
                    opts.update(steps=[1], weights_only=False)
                self.start(
                    mode,
                    width,
                    lab_public_key=key.public_key().public_bytes_raw().hex(),
                    **opts,
                )
                for n in range(1, 5):
                    self.advance(lab=True)
                    doc = self.docs[-1]
                    points = (
                        cp.lab_points(self.c, self.d, doc)
                        if mode != "full"
                        else {doc["point"]: doc}
                    )
                    proof = cp.make_ack(secret, doc, points)
                    cp.receive("one", self.root, self.target, proof)
                for n in range(1, 5):
                    expected = (
                        n >= 3 or mode == "full" or (mode == "milestone" and n == 1)
                    )
                    for base in (self.root, self.target):
                        self.assertEqual((base / r.state(n)).exists(), expected)
                        self.assertEqual((base / r.weight(n)).exists(), expected)
                replica.restore(self.target, self.base / "restored")
                with Journal(self.base / "restored", self.ident) as log:
                    self.assertEqual(len(log.load(True)["rng"]["logical"]), width)

    def test_closed_file_guard(self):
        from research import checkpoints as cp

        path = self.base / "guard"
        path.write_bytes(b"fixture")
        with patch.object(Path, "iterdir", side_effect=PermissionError):
            self.assertFalse(cp.busy({str(path)}))
            with path.open("rb"), self.assertRaises(OSError):
                cp.busy({str(path)})
