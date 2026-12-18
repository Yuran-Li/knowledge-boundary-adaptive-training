"""Synthetic CPU regression for the C2 fork, A2 gate and paired statistics."""

# ruff: noqa: E402, I001
import ast
import copy
import itertools
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import g2
from g2 import a, routing, routing_c, t, objectives
from common_e2 import dump, load
from test_cpu import Tiny
import train_g2 as train
import driver_g2 as driver
import evaluation_g2 as ev
import calibrate
import summary

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
torch.set_num_threads(1)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def close(self, x, y):
        torch.testing.assert_close(
            torch.as_tensor(x).double(),
            torch.as_tensor(y).double(),
            atol=2e-6,
            rtol=2e-5,
        )

    def test_c2_source_parity(self):
        # Pin the reused 5A microbatch builder and gradient SUM to the actual C2 code.
        def functions(file):
            return {
                n.name: ast.dump(n)
                for n in ast.parse(Path(file).read_text()).body
                if isinstance(n, ast.FunctionDef)
            }

        c = functions(g2.C / "trainer5.py")
        shared = functions(t.__file__)
        for name in ("examples", "sum_grads"):
            self.assertEqual(shared[name], c[name])
        self.assertEqual(load(g2.C / "config.yaml"), a.config())

    def test_gates(self):
        for hist in ([], ["RLVR"], ["OPSD"], ["OPSD", "SKIP"]):
            state = routing.initial([0], [0])
            state["history"][0] = [dict(action=v) for v in hist]
            for bits in itertools.product([0, 1], repeat=8):
                args = (state, [0], {0: bits}, {0: [1]})
                c = routing_c.plan(*args, "C", a.seed(1, 0, 0) + 987654)
                self.assertEqual(g2.plan(*args, 0, 0), c)
                visits, *rest = g2.plan(*args, 0, 0.03)
                self.assertEqual(visits[0].pop("aux"), not any(bits) and "OPSD" in hist)
                self.assertEqual((visits, *rest), c)
        with self.assertRaises(ValueError):
            g2.plan(state, [0], {0: [None] * 8}, {}, 0, 0.03)

    def compare(self, counts, prior):
        cfg = a.config()
        ids = list(range(8))
        state = routing.initial(ids, [])
        for i in prior:
            state["history"][i] = [dict(action="OPSD")]
        rewards = {i: [1] * n + [0] * (8 - n) for i, n in enumerate(counts)}
        enc = {
            i: ([1, 2], [8, 9], [j % 41 for j in range(129 + i)] + [3, 4]) for i in ids
        }
        roll = {i: [dict(token_ids=[j, 2, i, 4]) for j in ids] for i in ids}
        args = state, ids, rewards, {}
        c = routing_c.plan(*args, "C", 42)[0]
        active = sum(n < 8 for n in counts)
        ref = t.examples(c, [], roll, enc, {}, cfg)
        aa = routing.plan(*args, "A", 42)[0]
        aux = [v for v in t.examples(aa, [], roll, enc, {}, cfg) if v[0] == "SFT"]
        base = Tiny()

        def calc(work, visits=None, k=0.0):
            model = copy.deepcopy(base)
            p = model.embedding.weight
            opt = torch.optim.AdamW(
                [p],
                lr=cfg["lr"],
                betas=cfg["betas"],
                eps=cfg["eps"],
                weight_decay=cfg["weight_decay"],
            )
            grads = []
            events = []
            components = dict.fromkeys(("RLVR", "OPSD", "SFT"), 0.0)
            for rank in range(4):
                p.grad = torch.zeros_like(p)
                if visits is None:
                    for kind, i, x, h, y, adv, scale in work[rank::4]:
                        v = objectives.backward(model, x, h, y, kind, adv, scale, cfg)
                        components[kind] += float(v[0]) * scale
                else:
                    metrics, _, local = g2.shard(model, [p], work, cfg, rank, 4)
                    events += local
                    for name, row in metrics.items():
                        components[name] += row[3]
                grads.append(p.grad.clone())
            p.grad = sum(grads)
            grad = p.grad.clone()
            if work:
                torch.nn.utils.clip_grad_norm_([p], cfg["clip"])
                opt.step()
            self.assertEqual(bool(opt.state), bool(work))
            total = sum(components.values())
            if visits is not None:
                rows, n, loss = g2.summarize(visits, events, k)
                self.assertEqual(n, active)
                self.close(loss, total)
                self.assertEqual(
                    sum(v["SFT"] is not None for v in rows.values()),
                    len(aux) if k else 0,
                )
            return total, grad, p.detach(), components

        cl, cg, cp, cc = calc(ref)
        al, ag, _, _ = calc(aux)
        for k in (0.0, 0.031):
            visits, pool, cursor, _ = g2.plan(*args, 0, k)
            work = g2.examples(visits, roll, enc, {}, cfg, k)
            self.assertEqual(work[: len(ref)], ref)
            self.assertEqual(
                [w[:6] for w in work[len(ref) :]], [w[:6] for w in aux] if k else []
            )
            loss, grad, updated, values = calc(work, visits, k)
            for kind in ["RLVR", "OPSD"]:
                self.close(values[kind], cc[kind])
            self.close(values["SFT"], k * al)
            self.close(loss, cl + k * al)
            self.close(grad, cg + k * ag)
            if k == 0 or not aux:
                self.close(updated, cp)
            current = copy.deepcopy(state)
            routing.commit(current, visits, pool, cursor, 2, bool(work))
            self.assertEqual(current["updates"], int(active > 0))

    def test_gradient(self):
        for counts, h in [
            ([0] * 8, []),
            ([0] * 8, [0, 1, 2, 3, 4]),
            ([3] * 8, [1]),
            ([3, 4, 6, 0, 0, 0, 8, 8], [3, 5]),
            ([8] * 8, []),
            ([0] + [8] * 7, [0]),
        ]:
            self.compare(counts, h)

    def test_shift_eos(self):
        class Tok:
            eos_token = "!"

            def encode(self, s, **kwargs):
                return [ord(i) for i in s]

            def decode(self, v, **kwargs):
                return "".join(map(chr, v))

            def apply_chat_template(self, *args, **kwargs):
                return " "

        x, h, y = a.formatted(Tok(), dict(question="q", solution=" " * 131))
        self.assertEqual(y, [32] * 131 + [33, 10])
        v = {0: dict(action="OPSD", aux=True, rewards=[0] * 8)}
        w = g2.examples(
            v, {0: [dict(token_ids=[7])] * 8}, {0: (x, h, y)}, {}, a.config(), 0.01
        )[-1]
        self.assertEqual(w, ("SFT", 0, x, x, y, 0.0, 0.01))
        m = Tiny()
        val = objectives.backward(m, x, x, y, "SFT", 0.0, 0.01, a.config())
        z = m.head(m.embedding(torch.tensor([x[-1]] + y[:-1])))
        self.close(val[0], torch.nn.functional.cross_entropy(z, torch.tensor(y)))

    def test_settings_recovery(self):
        cfg = dict(a.config(), G2=dict(first=251, last=500, lambda_aux=0.012))
        with patch.object(g2, "load", return_value=copy.deepcopy(cfg)):
            self.assertEqual(g2.config()[1]["lambda_aux"], 0.012)
        for bad in (0, -1, math.nan, math.inf):
            cfg["G2"]["lambda_aux"] = bad
            with (
                patch.object(g2, "load", return_value=copy.deepcopy(cfg)),
                self.assertRaises(AssertionError),
            ):
                g2.config()
        self.assertEqual(list(train.batches(250, False, 500)), list(range(251, 501)))
        self.assertFalse(train.batches(500, False, 500))
        with self.assertRaises(AssertionError):
            train.batches(250, False, 750)
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            p = dest / "batches/0251"
            dump(p / "pending.json", dict(identity="G", batch=251, files={}))
            train.reconcile(dest, 250, "G")
            self.assertFalse((p / "metrics.json").exists())
            train.reconcile(dest, 251, "G")
            self.assertEqual(load(p / "metrics.json")["batch"], 251)
            with self.assertRaises(AssertionError):
                train.reconcile(dest, 251, "bad")
        self.assertTrue(driver.transient("ncclSystemError"))
        self.assertFalse(driver.transient("NCCL error AssertionError"))
        self.assertFalse(driver.transient("Unresolved training grade"))

    def test_calibration(self):
        x = torch.tensor([1.0, 0.0])
        y = torch.tensor([-1.0, 2.0])
        row = calibrate.measure(x, y)
        self.close(row["dot"], -1.0)
        self.close(row["ratio"], math.sqrt(5))
        self.assertIsNone(calibrate.measure(x * 1e-10, y)["ratio"])
        values = summary.grid([row], [0.2])[0]
        self.close(values["combined_mean"], (x + 0.2 * y).norm())
        self.close(values["degrees_mean"], math.degrees(math.atan2(0.4, 0.8)))
        self.close(summary.estimate([row] * 11, 10)[1]["candidate"], 0.1 / math.sqrt(5))
        with self.assertRaises(ValueError):
            summary.estimate([row], 10)

    def test_missing_and_relation(self):
        def draws(n):
            return [
                dict(
                    score=int(j < n),
                    grade="ok",
                    parseable=True,
                    truncated=False,
                    tokens=5,
                )
                for j in range(8)
            ]

        data = {
            i: dict(
                domain="Zero",
                region="Zero",
                arms={t: draws(i if t == "G2" else 0) for t in ("G2", *ev.CONTROLS)},
            )
            for i in range(3)
        }
        data[0]["arms"]["C2"][7].update(score=None, grade="unknown")
        for k, n in [(4, 3), (8, 2)]:
            row, delta = ev.contrast(data, [0, 1, 2], k, "avg", ["G2", "C2"])
            self.assertEqual(row["N"], n)
            self.close(row["G2-C2"], 300 / (k * n))
            self.close(delta.mean(), row["G2-C2"])
        self.assertEqual(
            len(ev.boot(np.array([1, 2]), np.random.default_rng(42))), 10000
        )
        self.assertEqual(ev.score(draws(2), 8, "joint")[0], 2 / 56)
        self.assertEqual(ev.contrast(data, [], 8, "avg", ["G2", "C2"])[0]["N"], 0)

    def test_end_to_end_analysis(self):
        data = {}
        for i in range(44):
            domain = ["Zero", "Zero", "Mixed", "All-correct"][i] if i < 4 else "Omni"
            arms = {}
            for tag in ("G2", *ev.CONTROLS):
                n = 1 if tag == "G2" and i == 0 else 0
                arms[tag] = [
                    dict(
                        score=int(j < n),
                        grade="ok",
                        parseable=True,
                        truncated=False,
                        tokens=10,
                    )
                    for j in range(8)
                ]
            data[i] = dict(domain=domain, region="high", arms=arms)
        groups = {"R0": [0], "Rpositive": [1], "C": [0], "B1+B2": [1], "A": []}
        scores, layers, diffs, checks = ev.analyze(data, [0, 1], groups)
        self.assertTrue(all(checks.values()))
        self.assertEqual(diffs[0]["delta"], 12.5)
        self.assertEqual(diffs[0]["lo"], 12.5)
        with TemporaryDirectory() as tmp:
            for name, rows in [
                ("scores", scores),
                ("relation", layers),
                ("delta", diffs),
            ]:
                ev.write(Path(tmp), name, rows)
                self.assertEqual(
                    len((Path(tmp) / name).read_text().splitlines()), len(rows) + 1
                )

    def test_smoke_stops_and_pause_blocks(self):
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "outputs"
            dump(dst / "smoke.json", dict(identity="x", restored=True, parent="fp"))
            dump(dst / "protocol.json", dict(parent_adapter="fp"))
            with (
                patch.object(driver, "identity", return_value="x"),
                patch.object(driver, "audit", side_effect=AssertionError),
            ):
                driver.full(dst, list("0123"), 0, "smoke")
            self.assertFalse((dst / "formal").exists())
            self.assertFalse((dst / "evaluation").exists())
            (dst.parent / "PAUSE").touch()
            with self.assertRaises(RuntimeError):
                driver.wait_turn(dst, [], "formal")


if __name__ == "__main__":
    unittest.main(verbosity=2)
