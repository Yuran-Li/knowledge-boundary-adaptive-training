import numpy as np, math, torch
from tiny import Network, reject
from reference import scalar
import f4, objective as op
from tools import *

errors = {}
tol = {"fp32": [1e-5, 1e-4], "fp64": [1e-9, 1e-7]}


def near(k, a, b, fp="fp32"):
    a, b = (torch.as_tensor(z, dtype=torch.double).detach() for z in (a, b))
    atol, rtol = tol[fp]
    assert a.shape == b.shape and ((a - b).abs() <= atol + rtol * b.abs()).all(), (
        k,
        (a - b).abs().max(),
    )
    errors[k] = max(errors.get(k, 0), float((a - b).abs().max()))


def boundaries():
    z = dict(
        g=math.log(0.02) - math.log(0.8),
        n=3,
        a=1,
        y=0,
        qa=math.log(0.95),
        pa=math.log(0.15),
        py=math.log(0.8),
        L=0.1,
    )
    cases = [
        z,
        z | dict(g=-2, qa=math.log(0.5), pa=math.log(0.2)),
        z | dict(n=0, L=None),
        z | dict(a=0),
        z | dict(g=2),
        z | dict(g=2.001),
        z | dict(g=0, n=0, L=None),
        z | dict(g=-1.999, n=0, L=None),
    ]
    for field, lim in [
        ("g", -2.0),
        ("qa", math.log(0.5)),
        ("pa", math.log(0.2)),
        ("py", z["pa"]),
        ("L", 0.0),
        ("L", 2.5),
    ]:
        for x in [math.nextafter(lim, -math.inf), lim, math.nextafter(lim, math.inf)]:
            if field == "L" and x < 0:
                continue
            patch = {field: x}
            if field == "g" and x > -2:
                patch.update(n=0, L=None)
            cases.append(z | patch)

    def fields(rows):
        data = {
            k: torch.tensor(
                [row[k] if row[k] is not None else math.nan for row in rows],
                dtype=torch.long if k in ("n", "a", "y") else torch.double,
            )
            for k in z
        }
        data["valid"] = torch.ones(len(rows), dtype=torch.bool)
        data["w3"] = torch.tensor(
            [
                op.strength(r["L"], 2.5 if r["g"] < 0 else 1.0) if r["n"] else 1.0
                for r in rows
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        return data

    for rows in [cases, [z] * 5, [cases[3]] * 4]:
        d = fields(rows)
        B, w, _ = f4.choose(**d)
        ref = [scalar(**r) for r in rows]
        assert (
            B.tolist() == [r[0] for r in ref]
            and not w.requires_grad
            and torch.equal(w[~B], d["w3"][~B])
        )
        near("w4", w, [r[2] for r in ref])
    for field, lim in [
        ("qa", math.log(0.5)),
        ("pa", math.log(0.2)),
        ("py", z["pa"]),
        ("g", -2.0),
    ]:
        for dest in (-math.inf, None, math.inf):
            d = fields([z])
            for k in ("qa", "pa", "py", "g"):
                d[k] = d[k].float()
            v = torch.tensor(lim, dtype=torch.float32)
            if dest is not None:
                v = torch.nextafter(v, torch.tensor(dest))
            d[field][0] = v
            if d["g"].item() > -2:
                d["n"].zero_()
                d["w3"] = torch.ones(1)
            expected = scalar(**{k: d[k].item() for k in z}, single=True)
            assert f4.choose(**d)[0].item() == expected[0]
    d = fields([z, cases[2], cases[4], z])
    d["valid"][-1] = False
    for k in ("qa", "pa", "py"):
        d[k][1:] = float("nan")
    assert f4.choose(**d)[0].tolist() == [True, False, False, False]
    faults = []
    for field, value in (
        ("L", -1.0),
        ("L", math.nan),
        ("g", math.nan),
        ("qa", math.nan),
        ("pa", math.inf),
        ("n", 8),
        ("n", -1),
    ):
        d = fields([z])
        d[field][0] = value
        reject(lambda: f4.choose(**d))
        faults.append(field + str(value))
    d = fields([z | dict(g=2.0)])
    d["L"][0] = math.nan
    reject(lambda: f4.choose(**d))
    faults.append("missing_positive_NLL")
    d = fields([z])
    d["qa"] = d["qa"][:0]
    reject(lambda: f4.choose(**d))
    faults.append("shape")
    # Same decision would be rejected on J: 0.13 / (0.13 + 0.35 + small tail) > 0.2.
    q = np.array([0.001, 0.8] + [0.199 / 126] * 126 + [1.0e-12] * 128)
    q /= q.sum()
    p = np.array([0.35, 0.13] + [0.01 / 126] * 126 + [0.51 / 128] * 128)
    j = np.argsort(-q)[:128]

    def probabilities(p, q):
        return dict(
            z,
            g=math.log(q[0] / p[0]),
            qa=math.log(q[1]),
            pa=math.log(p[1]),
            py=math.log(p[0]),
        )

    assert f4.choose(
        **fields([probabilities(p, q), probabilities(p / p[j].sum(), q / q[j].sum())])
    )[0].tolist() == [True, False]
    return dict(
        fp64_cases=len(cases),
        fp32_neighbors=12,
        faults=faults,
        minus=scalar(**z),
        full_vs_J=[True, False],
    )


def fixture(y, arm="F4", mask=None):
    mask = mask or [1] * len(y)
    return dict(
        key="toy-1",
        qid="toy",
        arm=arm,
        x=[3],
        u=[4],
        mask=mask,
        y=y,
        N=sum(mask),
        fixture=True,
    )


class Traced(f4.Probe):
    def decode(self, net, u, y, jobs, stats):
        super().decode(net, u, y, jobs, stats)
        for t, a, b, z in jobs:
            self.suffix[t] = list(z)


def compare(y, chunk, mask=None, positive=False):
    r = fixture(y, mask=mask)
    r3 = dict(r, arm="F3")
    m = Network()
    if positive:
        with torch.no_grad():
            m.head.weight[1, 0] -= 1.0
    trace = {}
    state = torch.get_rng_state()
    t, w, s = op.prepare(m, r3, chunk, trace=trace)
    calls = m.calls
    m.calls = []
    p = Traced(r, chunk)
    p.suffix = {}
    t4, w4, stats = p.prepare(m, r, chunk, 4)
    assert torch.equal(state, torch.get_rng_state()) and m.training and m.enabled
    assert torch.equal(t, t4) and torch.equal(w, p.w3) and calls == m.calls
    assert not w4.requires_grad and not t4.requires_grad and torch.all(w4 >= w)
    for k in (
        "positive",
        "negative",
        "decoded",
        "scored",
        "score_forwards",
        "greedy_forwards",
        "eval_forwards",
    ):
        assert s[k] == stats[k]
    candidates = set()
    for i, (g, a, z) in trace.items():
        assert g == p.signals[i][-1] and z == p.suffix.get(i, [])
        if a is not None:
            k, qy, py, qa, pa, g = p.signals[i]
            n, L, B, _ = p.meta[i]
            assert a == (k if g < 0 else y[i]) and len(z) == n
            oracle = scalar(g, n, k, y[i], qa, pa, py, L, True)
            assert B == oracle[0]
            near("old_weight", float(w[i]), oracle[1])
            if B:
                candidates.add(i)
        assert w4[i] == (1 if i in candidates else w[i])
    return dict(
        valid=r["N"],
        B=len(candidates),
        noncandidate=r["N"] - len(candidates),
        teacher_main=1,
        student_main=1,
        total_forwards=len(calls),
        triggers=s["negative"] + s["positive"],
        decoded=s["decoded"],
        scored=s["scored"],
        increment=0,
    )


def engineering():
    # Full-vocabulary EOS IDs via a synthetic padded linear head.
    class EosHead(torch.nn.Module):
        def __init__(self, head, which):
            super().__init__()
            self.head = head
            self.which = which

        def forward(self, x):
            z = self.head(x)
            v = torch.nn.functional.pad(z, (0, 151646 - z.shape[-1]), value=-100.0)
            v[..., 151645] = torch.where(x[..., self.which] > 0.5, 10.0, -100.0)
            return v

    for col, reason in [(1, "empty_anchor_eos"), (2, "empty_first_eos")]:
        net = Network()
        net.head = EosHead(net.head, col)
        r = fixture([0])
        _, w3, s3 = op.prepare(net, dict(r, arm="F3"), 1)
        _, w4, s4 = f4.Probe(r, 1).prepare(net, r, 1, 4)
        assert (
            w3.item() == w4.item() == 1
            and s4["B"] == s4["scored"] == 0
            and s3[reason] == s4[reason] == 1
        )
    r = fixture([0, 1])
    for extra in (
        dict(cache=True),
        dict(w3_shadow=[]),
        dict(arm="F3"),
        dict(mask=[1]),
        dict(prefix_offset=1),
    ):
        reject(lambda: f4.Probe(r | extra, 2))
    reject(lambda: f4.Probe(r, 2).full(torch.zeros(2, 157), torch.tensor([1, 0])))

    class Missing(f4.Probe):
        def score(self, *args, **kwargs):
            pass

    reject(lambda: Missing(r, 2).prepare(Network(), r, 2, 4))

    class Timeout(f4.Probe):
        def decode(self, *args):
            raise TimeoutError("synthetic timeout")

    net = Network()
    try:
        Timeout(r, 2).prepare(net, r, 2, 4)
    except TimeoutError:
        assert net.training and net.enabled
    else:
        raise AssertionError("timeout suppressed")
    return dict(eos_paths=2, cache_shift_arm_mask_missing_timeout=8)
