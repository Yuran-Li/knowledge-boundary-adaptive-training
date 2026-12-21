"""Independent scalar oracle for formal400 qloss, sharding and recovery."""

import random, contextlib, shutil, io
from types import SimpleNamespace
import torch
from src.kbat.common import ROOT, check, digest
from src.kbat.train import plan, dataset, DATA
from src.kbat.methods import GUIDANCE, method
from src.kbat.objectives import aligned, qloss, update_question, aggregate
from src.kbat.state import trajectory_key, verify_state

TOL = 3e-6


def rejects(fn, why):
    try:
        fn()
    except (ValueError, FileNotFoundError) as e:
        check(why in str(e), "wrong rejection " + str(e))
        return str(e)
    raise AssertionError("unexpected success " + why)


class Mini(torch.nn.Module):
    def __init__(self, w, t):
        super().__init__()
        self.w = torch.nn.Parameter(w.clone())
        self.t = torch.nn.Parameter(t.clone())
        self.teacher = False

    def get_base_model(self):
        return self

    def get_output_embeddings(self):
        return torch.nn.Identity()

    @contextlib.contextmanager
    def disable_adapter(self):
        self.teacher = True
        try:
            yield
        finally:
            self.teacher = False

    def model(self, input_ids, use_cache):
        return SimpleNamespace(
            last_hidden_state=(self.t if self.teacher else self.w)[input_ids]
        )


def numerical(kl, count):
    torch.manual_seed(71)
    w = torch.randn(10, 10) * 2
    t = torch.randn_like(w)
    net = Mini(w, t)
    jobs = [
        ([0, 1], [2, 3, 4], [5, 8, 9]),
        ([2], [7, 6], [0, 7, 6, 3, 8, 9]),
        ([3, 1, 2], [1], [8, 9]),
        ([4], [5], [1, 2, 3, 8, 9]),
        ([6], [7, 5], [0, 2, 8, 9]),
    ][:count]

    def reference(z, target, teacher):
        p = z.double().softmax(-1)
        if teacher is None:
            return -p[torch.arange(len(target)), target].log()
        q = teacher.double().softmax(-1)
        return (p * (p / q).log()).sum(-1)

    u = w.clone().requires_grad_()
    errors = {}
    per = []
    parts = []

    def near(name, x, y):
        v = float(
            (
                torch.as_tensor(x).detach().double()
                - torch.as_tensor(y).detach().double()
            )
            .abs()
            .max()
        )
        check(v < TOL, name + " error " + str(v))
        errors[name] = max(errors.get(name, 0), v)

    for x, h, y in jobs:
        target = t[[h[-1]] + y[:-1]] if kl else None
        ref = reference(u[[x[-1]] + y[:-1]], y, target)
        per.append(ref)
        z = aligned(w[x + y], len(x), len(y))
        teacher = aligned(t[h + y], len(h), len(y)).requires_grad_() if kl else None
        terms = qloss(z.requires_grad_(), y, teacher)
        near("token", terms, ref)
        terms.sum().backward()
        if kl:
            check(teacher.grad is None, "teacher gradient")
            check(
                not torch.allclose(reference(teacher, y, z), ref),
                "KL direction control",
            )
        check(
            not torch.allclose(ref.mean(), ref[:-2].mean()) if len(y) > 2 else True,
            "EOS control",
        )
        padded = torch.cat([w[x + y], torch.zeros(3, 10)])
        mask = torch.zeros(len(padded), dtype=torch.bool)
        mask[len(x) - 1 : len(x) - 1 + len(y)] = True
        near("causal_mask", padded[mask], z)
    expected = torch.stack([p.mean() for p in per]).mean()
    check(
        abs((expected - torch.cat(per).mean()).item()) > 1e-5,
        "global token mean control",
    )
    expected.backward()
    for shard in range(4):
        for j in range(shard, len(jobs), 4):
            x, h, y = jobs[j]
            net.zero_grad(set_to_none=True)
            loss = update_question(net, x, h if kl else y, y, kl, len(jobs))
            check(net.t.grad is None, "teacher grad")
            parts.append((j, net.w.grad.clone(), loss))
    parts.sort(key=lambda item: item[0])
    near("loss", sum(z for _, _, z in parts) / count, expected)
    aggregate(torch.stack([g.flatten() for _, g, _ in parts]), [net.w])
    near("gradient", net.w.grad, u.grad)
    single = Mini(w, t)
    for x, h, y in jobs:
        update_question(single, x, h if kl else y, y, kl, count)
    near("shards", single.w.grad, net.w.grad)
    norm = u.grad.norm()
    clip = 0.1
    near("norm", torch.nn.utils.clip_grad_norm_([net.w], clip), norm)
    grad = u.grad * (clip / (norm + 1e-6)).clamp(max=1.0)
    near("clipped", net.w.grad.norm(), grad.norm())
    lr = 5e-6 if kl else 5e-5
    opt = torch.optim.AdamW(
        [net.w], lr=lr, betas=(0.9, 0.95), weight_decay=0.01, eps=1e-8
    )
    opt.step()
    near("adamw", net.w, w * (1 - lr * 0.01) - lr * grad / (grad.abs() + 1e-8))
    check(opt.state[net.w]["step"].item() == 1, "one optimizer step")
    return errors


def recovery(cfg):
    def execute(stop):
        random.seed(42)
        torch.manual_seed(42)
        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([p], lr=cfg["lr"])
        draws = {}
        steps = []
        for j in range(1, 5):
            version = digest(p.tolist())
            key = trajectory_key("test", cfg, j, version, 0, [1])
            draws[key] = torch.rand(2) + random.random()
            if j == stop:
                st = dict(
                    run="test",
                    config=cfg,
                    version=version,
                    cursor=j - 1,
                    step=j - 1,
                    method=dict(presentations=(j - 1) * 8),
                    sampler=j - 1,
                    schedule=dict(step=j - 1, kind="constant", lr=cfg["lr"]),
                    rng=torch.get_rng_state(),
                    py=random.getstate(),
                    params=p.detach(),
                    opt=opt.state_dict(),
                )
                buf = io.BytesIO()
                torch.save(st, buf)
                buf.seek(0)
                ck = torch.load(buf, weights_only=True)
                verify_state(ck, "test", cfg, j - 1, version)
                rejects(
                    lambda: verify_state(ck, "other", cfg, j - 1, version),
                    "checkpoint run",
                )
                rejects(
                    lambda: verify_state(
                        ck, "test", cfg | {"dataset": "v2"}, j - 1, version
                    ),
                    "checkpoint run",
                )
                rejects(
                    lambda: verify_state(ck, "test", cfg, j - 1, "other"), "version"
                )
                p = torch.nn.Parameter(ck["params"])
                opt = torch.optim.AdamW([p])
                opt.load_state_dict(ck["opt"])
                random.setstate(ck["py"])
                torch.set_rng_state(ck["rng"])
                key = trajectory_key(
                    ck["run"], cfg, ck["cursor"] + 1, digest(p.tolist()), 0, [1]
                )
                check(
                    key in draws
                    and trajectory_key("other", cfg, j, version, 0, [1]) not in draws,
                    "replay isolation",
                )
            opt.zero_grad()
            (p - draws[key]).square().sum().backward()
            opt.step()
            steps.append(int(opt.state[p]["step"]))
        return [p.tolist(), steps, len(draws)]

    a = execute(0)
    check(a == execute(3) and a[1] == [1, 2, 3, 4] and a[2] == 4, "resume")
    return a


def run(tmp):
    from transformers import AutoTokenizer
    from src.kbat.handoff import validate_base

    tok = AutoTokenizer.from_pretrained(str(validate_base(True)), local_files_only=True)
    cfg = plan("B1")["config"]
    GUIDANCE["test_short"] = lambda solution: "Use substitution."
    alt = plan(
        "B1",
        dict(
            allow=["method_id", "guidance"],
            changes=dict(method_id="test/short", guidance="test_short"),
        ),
    )["config"]
    row = {
        "id": "toy",
        "problem": "Compute a sum.",
        "verified_solution": "First substitute both terms, then add.",
    }
    a, b = method(cfg), method(alt)
    x, h = a.encode(tok, row)
    xx, hh = b.encode(tok, row)
    check(
        x == xx
        and h != hh
        and len(h) > len(hh)
        and row["verified_solution"] in tok.decode(h)
        and row["verified_solution"] not in tok.decode(x)
        and "Use substitution." in tok.decode(hh),
        "teacher guidance",
    )
    check(
        a.supervision(h, [3, 4]) == b.supervision(hh, [3, 4])
        and {k for k in cfg if cfg[k] != alt[k]} == {"guidance", "method_id"},
        "fixed trajectory",
    )
    cases = {
        k: rejects(lambda: plan("B1", dict(changes={k: v})), "undeclared " + k)
        for k, v in dict(
            lr=0.3,
            G_distill=8,
            initial="bad",
            mask="all",
            objective="ce",
            normalization="token",
        ).items()
    }
    p = tmp / "data/train" / DATA
    shutil.copytree(ROOT / "data/train" / DATA, p)
    f = p / "train.jsonl"
    f.rename(p / "saved")
    cases["missing"] = rejects(lambda: dataset(cfg, tmp), "train.jsonl")
    f.symlink_to(tmp / "nonexistent-archive")
    cases["link"] = rejects(lambda: dataset(cfg, tmp), "symlink")
    f.unlink()
    f.write_text("changed")
    cases["changed"] = rejects(lambda: dataset(cfg, tmp), "member digest")
    cases["version"] = rejects(
        lambda: dataset(cfg | {"dataset": "v2"}, tmp), "dataset version"
    )
    return dict(
        tolerance=TOL,
        errors={f"{kl}-{n}": numerical(kl, n) for kl in [True, False] for n in [3, 5]},
        controls=cases,
        recovery=recovery(cfg),
        guidance=dict(student_equal=True, teacher_lengths=[len(h), len(hh)]),
    )
