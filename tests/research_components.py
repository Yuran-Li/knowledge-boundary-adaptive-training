"""Offline G8, I-SDPO and Native-Minimal differential tests. No historical regrading."""

import sys, os, itertools, json, tempfile, subprocess, collections, hashlib, math
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.kbat.router_b import decide, divisors, POLICIES
from src.kbat.baseline import core, routing
from src.kbat.baseline.protocol_guard import verify
from src.kbat.common import sha, read, digest, js

assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""


def all_routes():
    totals = collections.Counter()
    for y in itertools.product("10UF", repeat=8):
        c, w = y.count("1"), y.count("0")
        for a, (zero, d, m) in POLICIES.items():
            p = decide(y, a)
            expected = (
                "SKIP_SCORER_ERROR"
                if "F" in y
                else (
                    "GRPO"
                    if c * w
                    else (
                        zero
                        if w == 8
                        else "SKIP_ALL_CORRECT" if c == 8 else "SKIP_UNRESOLVED"
                    )
                )
            )
            assert p.action == expected
            assert p.mask == tuple(
                v != "U" and not expected.startswith("SKIP") for v in y
            )
            for v, x in zip(y, p.advantage):
                if expected != "GRPO" or v == "U":
                    assert x is None
                else:
                    n = c + w
                    assert x == (int(v) - c / n) / (
                        1 if a == "I-SDPO" else math.sqrt(c * w / (n * (n - 1))) + 1e-6
                    )
            if a != "I-SDPO":
                for prefix in ("", "Gemma-"):
                    assert routing.decision(y, prefix + a + "-1024") == p
            totals[a] += 1
    assert divisors([(3,), (4,), (16,), (17,), (23,)]) == {
        3: 4,
        4: 4,
        16: 6,
        17: 6,
        23: 6,
    }
    assert divisors([]) == {}
    return totals


def receipt(r, row, arm):
    assert r["rule"] == core.cfg(core.Q)["reward"] and r["version"] == "Native-Minimal"
    plans = [decide(r["rewards"][k : k + 8], arm) for k in range(0, 128, 8)]
    ids = [8 * i + j for i, p in enumerate(plans) for j, v in enumerate(p.mask) if v]
    assert r["masks"] == [list(p.mask) for p in plans] and r["actions"] == [
        p.action for p in plans
    ]
    assert r["advantage"] == [list(p.advantage) for p in plans] and ids == r["selected"]
    if row is not None:
        assert ids == row["trained_slots"] and row["divisors"] == {
            str(k): v for k, v in divisors([(j,) for j in ids]).items()
        }
        assert row["active"] == sum(any(p.mask) for p in plans)


def history(lab):
    stats = {}
    for model in core.MODELS if lab else [core.Q]:
        verify(model)
        for m, arm in core.cfg(model)["arms"].items():
            rows = read(core.asset(model + "/" + m + "/chain.json"))
            for z in rows:
                for key in ("receipt", "diag"):
                    receipt(
                        z[key],
                        z["step"] if key == "receipt" else None,
                        arm.removeprefix("Gemma-").removesuffix("-1024"),
                    )
            stats[model + "/" + m] = len(rows) * 16
    if lab:
        path = Path(lab)
        lock = read(root / "configs/research/native-b-v1.json")
        for d in [path, *path.parent.glob("*-native-minimal-b-g8-8k-level1-v1")]:
            assert sha(d / "reward_pin.json") == lock["pin"]
            for k, h in read(d / "reward_pin.json")["files"].items():
                assert sha(k) == h == lock["historical"][Path(k).name]
            for f in [d / "nm_worker.py", d / "worktree/src/kbat/phase1_routing.py"]:
                assert sha(f) == lock["historical"][f.name]
            s = read(d / "protocol.json")["scorers"]
            assert (
                s["reward_fp"] == lock["rule"]
                and s["routing"] == "B"
                and s["train"] == "Native-Minimal"
            )
        (folder,) = (path / "worktree/runs/train").glob("*I-SDPO-1024")
        for f in sorted(folder.glob("commit-???.json")):
            c = read(f)
            s = "%03d" % c["step"]
            row = folder / ("step-" + s + ".json")
            r = folder / ("graded-" + s + ".json")
            assert sha(r) == c["scoring"] and sha(row) == c["row"]
            receipt(read(r), read(row), "I-SDPO")
            receipt(read(folder / ("graded-4k-" + s + ".json")), None, "I-SDPO")
            stats["isdpo"] = 16 * c["step"]
    return stats


def fixtures(target, trial=None):
    (other,) = (target / "stage0c/isdpo/reference/runs/research").glob(
        "*isdpo*/nm_worker_target.py"
    )
    rule = core.cfg(core.Q)["reward"]
    result = []
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "synthetic" / "cases.json"
        p.parent.mkdir()
        cases = [
            ("x", ["2", []], "$2$", 0),
            ("x", ["2", []], "$7$", 0),
            ("x", ["2", []], "", 0),
            ("Choose. (A) 2 (B) 3 (C) 6", ["B", ["3"]], "$3$", 0),
            ("x", ["2", []], "$2$", 2),
            ("x", ["2", []], "$2$", 3),
        ]
        req = []
        for j, (q, t, text, fail) in enumerate(cases):
            args = [q, t, text, False, False, digest([j])]
            req.append([digest([rule, *args]), *args, fail])
        p.write_text(js(req))
        for attempt in range(3):

            def run(script, *prefix):
                env = dict(
                    os.environ,
                    KBAT_APPROVED_SCORER=core.integrity(),
                    KBAT_1024_MODEL=core.Q,
                    KBAT_DATA_ROOT=str(core.private()),
                )
                out = subprocess.check_output(
                    [sys.executable, "-IB", script, p, *prefix, str(attempt)],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    text=True,
                )
                return [
                    {k: v for k, v in json.loads(l).items() if k != "pid"}
                    for l in out.splitlines()
                ]

            a = run(root / "src/kbat/baseline/worker.py", "train")
            b = run(other)
            assert a == b, (a, b)
            if trial:
                (w,) = (trial / "runs/research").glob("*isdpo*/nm_worker_target.py")
                assert run(w) == a
            tags = "".join(x["reward"] for x in a)
            assert tags == ("10U1FF" if attempt < 2 else "10U11F"), tags
            result.append(tags)
    sys.path.insert(0, str(core.private() / "third_party/mv080"))
    from src.kbat.baseline.native import adapt

    q = "Choose. (A) 2 (B) 3 (C) 6"
    t = ["B", ["3"]]
    assert adapt(q, t, "0", "(B) 3")[0] == "1" and adapt(q, t, "0", "(B) 2")[0] == "U"
    assert adapt("x", ["z", ["x"]], "0", "x")[0] == "1"
    for x in "UF":
        assert adapt(q, t, x, "(B) 3")[0] == x
    return result


def kernels():
    import torch
    from research.isdpo import kernel as b
    from src.kbat.baseline.loss import bounded_kl

    torch.manual_seed(42)
    z = torch.randn(7, 257, requires_grad=True)
    teacher = torch.randn_like(z) * 3
    a = b.target(teacher)
    u = torch.ones(7)
    v = torch.zeros_like(u)
    cost, trace = b.terms(a, z, u, v)
    for change in [dict(is_max=1.0), dict(entropy_beta=0.0)]:
        after, t = b.terms(a, z, u, v, **change)
        assert not torch.equal(cost, after) and torch.equal(t[:, :5], trace[:, :5])
        assert torch.equal(
            t[:, 5 if "is_max" in change else 10],
            trace[:, 5 if "is_max" in change else 10],
        )
    # Independent expression. Compare the signed BiKL and full student gradient.
    qraw, idx = teacher.topk(128, dim=-1)
    q = qraw.log_softmax(-1)
    p = z.gather(1, idx).log_softmax(-1)
    # Construct both probabilities first to match production FP32 backward accumulation order.
    teacher_prob, student_prob = q.exp(), p.exp()
    f = (teacher_prob * (q - p)).sum(-1)
    rev = (student_prob * (p - q)).sum(-1)
    full = teacher.log_softmax(-1)
    entropy = -(full.exp() * full).sum(-1)
    expected = (-entropy).exp() * 2 * (0.5 * f + 0.5 * rev)
    assert torch.equal(cost, expected)
    g = torch.autograd.grad(cost.sum(), z)[0]
    ref = torch.autograd.grad(expected.sum(), z)[0]
    assert torch.isfinite(g).all() and torch.equal(g, ref)
    assert torch.equal(trace[:, 0], f) and torch.equal(trace[:, 1], rev)
    for bad in (dict(is_max=3.0), dict(is_max=0.0), dict(entropy_beta=-1.0)):
        try:
            b.terms(a, z, u, v, **bad)
        except AssertionError:
            pass
        else:
            raise AssertionError("accepted out-of-domain weight")
    x = torch.zeros(2)
    b.ema_update(x, torch.ones(2))
    assert torch.equal(x, torch.full_like(x, 0.05))
    import io

    f = io.BytesIO()
    torch.save({"ema": x, "updates": 1}, f)
    f.seek(0)
    y = torch.load(f, weights_only=True)["ema"]
    b.ema_update(y, torch.ones(2), 0.2)
    assert torch.allclose(y, torch.full_like(y, 0.24)) and torch.equal(
        x, torch.full_like(x, 0.05)
    )
    vals = [bounded_kl(z, teacher, d) for d in (True, False)]
    assert not torch.equal(*vals)
    for d in (True, False):
        base = bounded_kl(z, teacher, d)
        assert not torch.equal(base, bounded_kl(z, teacher, d, k=64))
        assert not torch.equal(base, bounded_kl(z, teacher, d, cap=None))
    return "PASS"


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                routes=all_routes(),
                history=history(sys.argv[2] if len(sys.argv) > 2 else None),
                fixtures=fixtures(Path(sys.argv[1])),
                kernels=kernels(),
                gpu="GPU_RUNTIME_PENDING",
            )
        )
    )
