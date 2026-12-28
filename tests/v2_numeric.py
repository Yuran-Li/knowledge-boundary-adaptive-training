"""CPU differential tests. PIN outputs were captured before extraction."""

import itertools, sys, os, json, math, types, importlib, contextlib, collections
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kbat import grpo
from src.kbat.baseline import loss, routing, core
from src.kbat.common import sha, read, digest
from research import records
import torch

assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
errors = collections.defaultdict(float)


def eq(key, x, y):
    a, b = map(lambda v: torch.as_tensor(v).detach(), (x, y))
    assert a.shape == b.shape
    err = float((a - b).abs().max())
    assert err <= 2e-6, (key, err, a, b)
    errors[key] = max(errors[key], err)


def load(tree, name):
    (x,) = (tree / "runs/research").glob("*isdpo*")
    mod = types.ModuleType(name)
    mod.__path__ = [str(x / "worktree/src/kbat")]
    sys.modules[name] = mod
    worker = importlib.import_module(name + ".bikl")
    group = importlib.import_module(name + ".g8")
    expected = records.config(
        core.Q, "isdpo" if name == "old" else "isdpo-kbat", "level1", "vast"
    )
    plan = read(x / "I-SDPO-1024.json")
    assert (
        plan["config"] == expected["recipe"]
        and worker.MIXED == expected["components"]["mixed"]
    )
    assert sha(Path(group.__file__).with_name("phase1_routing.py")) == sha(
        ROOT / "src/kbat/router_b.py"
    )
    assert (
        sha(Path(worker.__file__))
        == read(x / "protocol.json")["code"]["src/kbat/bikl.py"]
    )
    return worker, group, plan["config"]


def oracle():
    f = ROOT / "tests/pin_grpo.json"
    assert sha(f) == "3747be0f7d7fba7e7427dd5d036d4b04bde98f25068185ee576f6b23f467ac42"
    for row in read(f)["rows"]:
        a = torch.tensor(row["adv"], requires_grad=True)
        z = torch.linspace(-4, -1, len(a), requires_grad=True)
        old = z.detach().clone().requires_grad_()
        ref = (z.detach() + 0.37).requires_grad_()
        recipe = grpo.ORIGINAL if row["arm"] == "I-SDPO" else grpo.STANDARD
        v, r, *_ = grpo.policy(
            recipe, z, old, None if recipe == grpo.ORIGINAL else ref, a
        )
        v.mean().backward()
        eq("pin_value", v, row["value"])
        eq("pin_grad", z.grad, row["grad"])
        assert r.requires_grad and torch.all(r == 1) and z.grad.abs().sum() > 0
        assert a.grad is ref.grad is old.grad is None
    for recipe in [grpo.STANDARD, grpo.ORIGINAL]:
        z = torch.tensor(
            [-4.0, -3.0, -1.0, -1.0, -2.0, -2.0, -8.0, -2.0], requires_grad=True
        )
        ratio = torch.tensor([0.5, 1.5, 4.0, 4.0, 1.0, 1.0, 0.1, 2.0])
        a = torch.tensor([0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.2, -0.5])
        old = z.detach() - ratio.log()
        ref = z.detach() + torch.tensor([0.3, -0.5, 0.2, -0.3, 0.4, 0.4, 7.0, -1.0])
        value, r, pg, kl = grpo.policy(
            recipe, z, old, ref if recipe == grpo.STANDARD else None, a
        )
        q = z.detach().clone().requires_grad_()
        exp = (q - old).exp()
        clipped = torch.where(a > 0, exp.clamp_max(1.2), exp.clamp_min(0.8))
        if recipe == grpo.STANDARD:
            clipped = torch.where(a < 0, clipped.clamp_max(3), clipped)
        expected = -a * clipped
        eq("clip", pg, expected)
        if recipe == grpo.STANDARD:
            d = ref - q
            term = (torch.expm1(d) - d).clamp(-10, 10)
            eq("kl", kl, term)
            expected = expected + 0.001 * term
        eq("oracle", value, expected)
        eq(
            "oracle_grad",
            torch.autograd.grad(value.sum(), z)[0],
            torch.autograd.grad(expected.sum(), q)[0],
        )


def routes(backends):
    totals = collections.Counter()
    actions = {
        "grpo": "SKIP_ZERO",
        "m1": "OPSD",
        "m1-f": "OPSD",
        "isdpo": "SDPO",
        "isdpo-kbat": "SDPO",
    }
    for y in itertools.product("10UF", repeat=8):
        c, w = y.count("1"), y.count("0")
        for name, zero in actions.items():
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
            b, g, cfg = backends[name]
            p = g.decision(y, cfg["arm"])
            keep = tuple(v in "10" and not expected.startswith("SKIP") for v in y)
            assert p.action == expected and p.mask == keep
            ids = [(i,) for i, k in enumerate(keep) if k]
            assert g.divisors(ids) == {i: len(ids) for i, in ids}
            n = c + w
            for i, v in enumerate(y):
                if expected != "GRPO" or not keep[i]:
                    assert p.advantage[i] is None
                else:
                    scale = (
                        1
                        if name == "isdpo"
                        else math.sqrt(c * w / (n * (n - 1))) + 1e-6
                    )
                    assert p.advantage[i] == (int(v) - c / n) / scale
            totals[name] += 1
    assert sum(totals.values()) == 327680
    return totals


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora = torch.nn.Parameter(torch.linspace(-0.25, 0.25, 257))
        self.register_buffer("base", torch.sin(torch.arange(257.0) / 9))
        self.disabled = False
        self.refs = 0

    def get_base_model(self):
        return self

    def get_output_embeddings(self):
        return torch.nn.Identity()

    @contextlib.contextmanager
    def disable_adapter(self):
        assert not self.training and not self.disabled and not torch.is_grad_enabled()
        self.disabled = True
        self.refs += 1
        try:
            yield
        finally:
            self.disabled = False

    def model(self, input_ids, use_cache):
        h = input_ids.float().unsqueeze(-1) / 40 * self.base
        if not self.disabled:
            h = h + self.lora
        return types.SimpleNamespace(last_hidden_state=h)


def backend(name, entry, tags, shards=4):
    worker, g, cfg = entry
    tags = list(tags.ljust(128, "U"))
    pairs = [([2, 7], [11, 13]) for _ in range(16)]
    ys = [[4, 7, 12, 1][: 1 + j % 4] for j in range(128)]
    jobs = g.jobs(cfg, pairs, ys, tags)
    den = g.divisors(jobs)
    assert len(set(j[0] for j in jobs)) == len(jobs)
    n = len(set(j[0] // 8 for j in jobs))
    net = Tiny()
    tr = []

    def track(frame, event, arg):
        if event == "call" and frame.f_code is worker.policy.__code__:
            kw = frame.f_locals
            tr.append(
                (
                    kw["recipe"],
                    kw["ref"] is not None,
                    float(kw["advantage"]),
                    len(kw["lp"]),
                )
            )

    sys.setprofile(track)
    try:
        if worker is grpo:
            os.environ["KBAT_1024_MODEL"] = core.Q
            from src.kbat.baseline.runtime import calculate, aggregate

            buf = torch.zeros(128, 257)
            ledger = []
            for rank in range(shards):
                shard = [v for v in jobs if v[0] // 8 % shards == rank]
                ledger += calculate(net, [net.lora], shard, True, buf, den)
            result = sum(r["loss"] / r["divisor"] for r in ledger)
            aggregate([buf[j] for j in den], [net.lora])
            grad = net.lora.grad
            assert (
                torch.count_nonzero(buf[[i for i in range(128) if i not in den]]) == 0
            )
        else:
            buf = torch.zeros(129, 257)
            buf[128] = net.lora.detach().flip(0) + 0.3
            meta = dict(
                ema=worker.fp(buf[128]),
                diag=True,
                lp={j: [-5.0] * len(y) for j, x, h, y, w in jobs if w == "SDPO"},
            )
            ledger = []
            for rank in range(shards):
                group = [v for v in jobs if v[0] // 8 % shards == rank]
                ledger += worker.calculate(net, [net.lora], group, buf, den, meta)
            ledger.sort(key=lambda v: v["j"])
            B, _, _ = worker.combine([net.lora], buf, jobs, ledger)
            eq("branch_sum", net.lora.grad, B.sum(0))
            worker.measure(B, [net.lora])
            result = sum(
                r["loss"] / r["divisor"] for r in ledger if r["branch"] == "GRPO"
            )
            grad = B[1]
            assert (
                torch.count_nonzero(buf[[i for i in range(128) if i not in den]]) == 0
            )
    finally:
        sys.setprofile(None)
    count = sum(isinstance(v[-1], tuple) for v in jobs)
    assert net.refs == (0 if name == "isdpo" else count)
    assert all(
        t[0] == ("isdpo-original-v1" if name == "isdpo" else "kbat-grpo-v1")
        and t[1] == (name != "isdpo")
        for t in tr
    )
    assert sum(t[3] for t in tr) == sum(
        len(y) for _, _, _, y, w in jobs if isinstance(w, tuple)
    )
    assert len(tr) == sum(
        math.ceil(len(y) / int(os.environ["KBAT_CHUNK"]))
        for _, _, _, y, w in jobs
        if isinstance(w, tuple)
    )
    return (
        result,
        grad.detach(),
        net.lora.grad.detach(),
        dict(calls=tr, refs=net.refs, N=n),
    )


def refusal(fn):
    try:
        fn()
    except (ValueError, AssertionError, RuntimeError, KeyError):
        return
    raise AssertionError("invalid binding accepted")


def simulation(back):
    import tempfile

    old, new = [back[k][2] for k in records.ISD_METHODS]
    mod = importlib.import_module("matched.state")
    for a, b in ((old, new), (new, old)):
        rec = dict(
            config=a,
            run="sim",
            version="v",
            step=2,
            cursor=2,
            updates=1,
            sampler=2,
            method={"presentations": 32},
            schedule=mod.schedule(a, 1),
        )
        mod.verify_state(rec, "sim", a, 2, "v")
        refusal(lambda: mod.verify_state(rec, "sim", b, 2, "v"))
        assert mod.schedule(a, 1)["lr"] == 5e-6 * 63 / 64
        assert mod.trajectory_key(
            "sim", a, 1, a["initial"], 1, [2]
        ) == mod.trajectory_key("sim", b, 1, b["initial"], 1, [2])
        assert mod.trajectory_key("sim", a, 2, "new", 1, [2]) != mod.trajectory_key(
            "sim", b, 2, "old", 1, [2]
        )
    for v, name in ((old, "old"), (new, "matched")):
        api = importlib.import_module(name + ".evaluation.g8_level1")
        seal = dict(weight_id="a", manifest_sha="m", config_sha=digest(v), code="c")
        model = dict(
            seal,
            steps=64,
            kind="lora",
            source="training",
            run_id=api.EXTENDED + "-" + v["arm"],
            method_id=v["method_id"],
        )
        api.authorize(v["arm"], model, seal)
        refusal(
            lambda: api.authorize(
                v["arm"],
                dict(model, method_id=(old if name == "matched" else new)["method_id"]),
                seal,
            )
        )
    # All technical failures abort before creating a receipt, including cached attempts.
    os.environ.update(KBAT_APPROVED_SCORER=core.integrity(), KBAT_1024_MODEL=core.Q)
    from src.kbat.baseline import reward

    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for key in ["x", "y"]:
            (d / (key + ".json")).write_text(
                json.dumps(dict(visible=key, reward="F", rule=reward.rule))
            )
        try:
            reward.grade([["x"], ["y"]], d, 1)
        except RuntimeError as err:
            assert "systemic scorer failure" in str(err)
        else:
            raise AssertionError("systemic failure")
    z = torch.ones(2, requires_grad=True)
    refusal(lambda: grpo.policy(grpo.STANDARD, z, z, None, z))
    refusal(lambda: grpo.policy(grpo.ORIGINAL, z, z, z, z))
    refusal(lambda: grpo.policy("fallback", z, z, z, z))
    refusal(lambda: routing.decision("1U0F", "M1-1024"))
    refusal(lambda: routing.decision("1000000X", "M1-1024"))


def test(old, new, bounded):
    torch.set_num_threads(1)
    oracle()
    back = {
        m: (grpo, routing, records.config(core.Q, m, "level1", "vast")["recipe"])
        for m in core.METHODS
    }
    back.update({"isdpo": load(old, "old"), "isdpo-kbat": load(new, "matched")})
    limit = load(bounded, "bounded")
    totals = routes(back)
    tags = "10000U00" + "U101UU00" + "11111111" + "10F00000"
    os.environ["KBAT_CHUNK"] = "2"
    pure = {m: backend(m, v, tags) for m, v in back.items()}
    for m in ("m1", "m1-f", "isdpo-kbat"):
        for i in (0, 1):
            eq("matched", pure["grpo"][i], pure[m][i])
    for i, x in enumerate(backend("isdpo-kbat", limit, tags)[:2]):
        eq("smoke_worker", pure["grpo"][i], x)
    for m in records.ISD_METHODS:
        joint = backend(m, back[m], tags + "00000000")
        for i in (0, 1):
            eq("joint", joint[i] * 3, pure[m][i] * 2)
        for i, x in enumerate(backend(m, back[m], tags + "00000000", 1)[:3]):
            eq("rank_sum", x, joint[i])
    sd = [backend(m, back[m], "00000000") for m in records.ISD_METHODS]
    eq("sdpo_only", sd[0][2], sd[1][2])
    assert sd[0][2].abs().sum() > 0
    for m, (b, g, cfg) in back.items():
        assert g.jobs(cfg, [([2], [3])] * 16, [[5]] * 128, list("U" * 128)) == []
    os.environ["KBAT_CHUNK"] = "128"
    for i, x in enumerate(backend("isdpo-kbat", back["isdpo-kbat"], tags)[:2]):
        eq("chunk", x, pure["grpo"][i])
    simulation(back)
    assert not torch.cuda.is_initialized()
    return dict(
        status="CPU_PASS",
        dtype="float32",
        atol=2e-6,
        rtol=0,
        max_abs=dict(errors),
        failures=[],
        routes=totals,
        workers={m: p[3] for m, p in pure.items()},
        shared=sha(ROOT / "src/kbat/grpo.py"),
        origins={k: str(v[0].__file__) for k, v in back.items()},
    )


if __name__ == "__main__":
    print(json.dumps(test(*map(Path, sys.argv[1:]))))
