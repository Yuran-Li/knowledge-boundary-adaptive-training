"""Independent CPU tests. No weights, study answers, CUDA or real queue queries."""

import copy
import itertools
import math
import os
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from common_e2 import a, dump, digest, local_modules
import eaft
import driver
import evaluation_e2 as evaluation
import objectives
import routing
import trainer5
import train_e2

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
torch.set_num_threads(1)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(41, 12)
        self.head = torch.nn.Linear(12, 41, bias=False).requires_grad_(False)
        self.calls = 0

    def get_output_embeddings(self):
        return self.head

    def get_base_model(self):
        return self

    def model(self, input_ids, use_cache):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))

    def disable_adapter(self):
        return nullcontext()


def reference(z, y):
    # Independent double-precision forward and analytic gradient for frozen weights.
    z = z.detach().double()
    q = z.sort(descending=True).values[:, :20].softmax(-1)
    w = -torch.special.xlogy(q, q).sum(-1) / 3
    valid = y != -100
    w[~valid] = 0
    y = y.clamp_min(0)
    n = max(int(valid.sum()), 1)
    ce = z.logsumexp(-1) - z[torch.arange(len(z)), y]
    grad = z.softmax(-1) - torch.nn.functional.one_hot(y, z.shape[1])
    return (w * ce).sum() / n, grad * w[:, None] / n


class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def close(self, x, y):
        torch.testing.assert_close(
            torch.as_tensor(x).double(),
            torch.as_tensor(y).double(),
            atol=2e-6,
            rtol=2e-5,
        )

    def test_entropy_gradient_mask(self):
        z = torch.zeros(2, 41, requires_grad=True)
        with torch.no_grad():
            z[1, 0] = 1000
        w = eaft.entropy_weight(z)
        self.close(w, [math.log(20) / 3, 0])
        self.assertFalse(w.requires_grad)
        for n in (1, 7, 137):
            z = torch.randn(n, 41, requires_grad=True)
            y = z.argmin(-1)
            y[1::3] = -100
            target, g = reference(z, y)
            values, _, w = eaft.terms(z, y)
            loss = values.sum() / (y != -100).sum()
            loss.backward()
            self.close(loss, target)
            self.close(z.grad, g)
            self.assertLess(z.grad[0, y[0]], 0)
            self.assertFalse(w.requires_grad)
            self.assertEqual(len(w), int((y != -100).sum()))
        self.assertEqual(eaft.terms(z, torch.full_like(y, -100))[0].numel(), 0)
        self.assertIsNone(eaft.supervised(Tiny(), [1], [], 1)[1])

    def test_chunk_shift_and_gradient(self):
        for n in (1, 19, 259):
            m = Tiny()
            x = [4, 7, 2]
            y = [j % 41 for j in range(n)]
            z = m.head(m.embedding(torch.tensor([x[-1]] + y[:-1])))
            target, g = reference(z, y=torch.tensor(y))
            z.backward(g.float())
            grad = m.embedding.weight.grad.clone()
            for chunk in (7, 128, 512):
                m.zero_grad()
                m.calls = 0
                val, row = eaft.supervised(m, x, y, 1, chunk)
                self.assertEqual(m.calls, 1)
                self.close(val[0], target)
                self.close(m.embedding.weight.grad, grad)
                self.assertEqual(row["tokens"], n)
                self.assertEqual(sum(row["bins"]), n)
                self.close(
                    row["ce"], torch.nn.functional.cross_entropy(z, torch.tensor(y))
                )

    def test_full_g8_gate(self):
        for hist in (
            [],
            [dict(action="RLVR")],
            [dict(action="OPSD")],
            [dict(action="OPSD"), dict(action="RLVR")],
        ):
            state = routing.initial(["i"], [])
            state["history"]["i"] = hist
            for bits in itertools.product(range(2), repeat=8):
                rewards = {"i": bits}
                plan = eaft.plan(state, ["i"], rewards, {}, 0)
                self.assertEqual(
                    plan,
                    routing.plan(
                        state, ["i"], rewards, {}, "A", a.seed(1, 0, 0) + 987654
                    ),
                )
                expected = (
                    "SKIP"
                    if sum(bits) == 8
                    else "RLVR"
                    if sum(bits)
                    else "SFT"
                    if any(v["action"] == "OPSD" for v in hist)
                    else "OPSD"
                )
                self.assertEqual(plan[0]["i"]["action"], expected)
                self.assertFalse(plan[3])
        with self.assertRaises(ValueError):
            routing.action([0] * 7 + [None], 1)

    def joint(self, numbers, history, force):
        cfg = a.config()
        ids = list(range(len(numbers)))
        state = routing.initial(ids, [])
        for i in history:
            state["history"][i].append(dict(action="OPSD"))
        rewards = {i: [1] * n + [0] * (8 - n) for i, n in enumerate(numbers)}
        visits, pool, cursor, picks = eaft.plan(state, ids, rewards, {}, 0)
        roll = {i: [dict(token_ids=[j, 4, 3]) for j in range(8)] for i in ids}
        enc = {i: ([1, 2], [5, 6], [j % 41 for j in range(131 + i)]) for i in ids}
        work = trainer5.examples(visits, picks, roll, enc, {}, cfg)
        base = Tiny()
        results = []
        for method in ("A", "E"):
            m = copy.deepcopy(base)
            p = m.embedding.weight
            opt = torch.optim.AdamW(
                [p],
                lr=cfg["lr"],
                eps=cfg["eps"],
                betas=tuple(cfg["betas"]),
                weight_decay=cfg["weight_decay"],
            )
            grads = []
            total = sft = 0.0
            for rank in range(4):
                p.grad = torch.zeros_like(p)
                if method == "A":
                    for k, i, x, h, y, adv, scale in work[rank::4]:
                        val = objectives.backward(m, x, h, y, k, adv, scale, cfg)
                        total += float(val[0]) * scale
                        if k == "SFT":
                            sft += float(val[0])
                else:
                    context = (
                        patch.object(
                            eaft, "entropy_weight", lambda z: z.new_ones(len(z))
                        )
                        if force
                        else nullcontext()
                    )
                    with context:
                        metrics, _, stats = eaft.shard(m, [p], work, cfg, rank, 4)
                    total += sum(r[3] for r in metrics.values())
                    sft += metrics["SFT"][0]
                    self.assertEqual(
                        set(stats), {r[1] for r in work[rank::4] if r[0] == "SFT"}
                    )
                grads.append(p.grad.clone())
            p.grad = sum(grads)
            before = p.grad.clone()
            if work:
                torch.nn.utils.clip_grad_norm_([p], cfg["clip"])
                opt.step()
            self.assertEqual(bool(opt.state), bool(work))
            results.append((sft, total, before, p.detach(), *grads))
        for left, right in zip(*results, strict=True):
            self.close(left, right)
        routing.commit(state, visits, pool, cursor, 2, bool(work))
        self.assertEqual((state["progress"], state["updates"]), (1, int(bool(work))))

    def test_a2_one_step(self):
        self.joint([0, 4, 0, 8, 8, 8, 8, 8], [0], True)
        self.joint([0, 0, 4, 8, 8, 8, 8, 8], [0, 1], True)
        self.joint([8, 3, 0, 8, 1, 8, 8, 8], [1], False)
        self.joint([8] * 8, [], False)

    def test_pairs(self):
        data = {
            ("Zero", i): dict(E2=dict(s=i, unknown=[]), A2=dict(s=0, unknown=[]))
            for i in range(4)
        }
        data["Zero", 3]["A2"]["unknown"] = [[0, "grading_failure"]]
        r = evaluation.paired(data, {1, 2, 3}, "P", "avg", "A2")
        self.assertEqual((r["n"], r["pp"], r["lo"], r["hi"]), (2, 18.75, 12.5, 25))
        self.assertEqual(r["excluded"], {"A2/grading_failure": 1})
        self.assertEqual(evaluation.score(2, 8, "joint"), 2 / 56)
        self.assertEqual(evaluation.verdict(0, 1), "值得进一步验证")
        self.assertEqual(evaluation.verdict(0, 0), "未见共同改善")
        self.assertIn("取舍", evaluation.verdict(1, -1))

    def test_end_and_grading(self):
        self.assertEqual(list(train_e2.batches(250, False, 500)), list(range(251, 501)))
        self.assertEqual(list(train_e2.batches(499, False, 500)), [500])
        self.assertEqual(list(train_e2.batches(500, False, 500)), [])
        self.assertEqual(list(train_e2.batches(250, True, 500)), [251])
        with self.assertRaises(AssertionError):
            train_e2.batches(250, False, 750)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            batch = list(range(8))
            answers = [dict(token_ids=[3], text="sample", finish_reason="stop")] * 16
            raw = root / "roll-0.json"
            dump(
                raw,
                dict(
                    sha="s",
                    ids=batch,
                    seeds=[a.seed(1, 0, j) for j in range(0, 64, 4)],
                    responses=answers,
                ),
            )
            before = digest(raw)
            args = (
                root,
                0,
                batch,
                0,
                "s",
                None,
                None,
                None,
                {i: dict(answer="1") for i in batch},
                False,
            )
            with patch.object(
                trainer5,
                "evaluate_batch",
                return_value=[dict(score=None, grade="grading_failure")] * 16,
            ):
                with self.assertRaises(RuntimeError):
                    train_e2.samples(*args)
            self.assertEqual(before, digest(raw))
            self.assertFalse((root / "grades-0.json").exists())
            with patch.object(
                trainer5,
                "evaluate_batch",
                return_value=[dict(score=1, grade="correct")] * 16,
            ):
                self.assertEqual(len(train_e2.samples(*args)), 16)
            with patch.object(trainer5, "evaluate_batch", side_effect=AssertionError):
                self.assertEqual(len(train_e2.samples(*args)), 16)
            self.assertEqual(before, digest(raw))

    def test_recovery(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            batch = root / "batches/0251"
            dump(batch / "pending.json", dict(identity="E", batch=251, files={}))
            train_e2.reconcile(root, 250, "E")
            train_e2.reconcile(root, 251, "E")
            self.assertTrue((batch / "metrics.json").exists())
            for progress, run in [(250, "E"), (251, "B"), (501, "E")]:
                with self.assertRaises(AssertionError):
                    train_e2.reconcile(root, progress, run)
            with self.assertRaises(FileNotFoundError):
                train_e2.reconcile(root, 252, "E")
            dump(root / "tests/training.json", dict(passed=True, adapter="a"))
            self.assertFalse(driver.d2_done(root))
            with (
                patch.object(driver.run5, "available", side_effect=AssertionError),
                patch.object(driver.time, "sleep", side_effect=InterruptedError),
                patch.object(driver, "D2", root),
                patch("builtins.print"),
            ):
                with self.assertRaises(InterruptedError):
                    driver.wait_turn(root, list("01234567"))
            files = (
                "REPORT.md",
                "results.csv",
                "paired_questions.csv",
                "unknown_grades.csv",
            )
            for f in files:
                (root / f).write_text("fixture")
            dump(
                root / "completion.json",
                dict(
                    engineering_pass=False,
                    checkpoint="a",
                    sha256={p: digest(root / p) for p in files},
                ),
            )
            self.assertTrue(driver.d2_done(root))
            dump(root / "logs/recovery-shared.json", dict(last=dict(event="blocked")))
            with self.assertRaises(RuntimeError):
                driver.d2_done(root)
        self.assertIn("phase5a_kbat", local_modules()["trainer5"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
