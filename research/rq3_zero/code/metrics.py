"""Same-state diagnostic. h is greedy, a is the actual anchor."""

from tools import *
import f4, objective as op


def local(S, T, J, y, h, cap):
    lp = S.double().log_softmax(-1)
    lq = T.double().log_softmax(-1)
    q = lq.exp()
    r = q * (lq - lp)
    active = q if cap is None else q * (r <= cap)
    grad = lp.exp() * active.sum(-1, keepdim=True) - active
    at = lambda k: (grad * (J == k[:, None])).sum(-1)
    return grad, at(y) - at(h), at(h), ((J == h[:, None]) & (r > 0.06)).any(-1)


def decide(g, n, a, y, qa, pa, py, L):
    old = op.strength(L, 2.5 if g < 0 else 1.0) if n else 1.0
    d = lambda v: torch.tensor([v], dtype=torch.float32)
    B, w, _ = f4.choose(
        torch.tensor([True]),
        d(g),
        torch.tensor([n]),
        torch.tensor([a]),
        torch.tensor([y]),
        d(qa),
        d(pa),
        d(py),
        torch.tensor([L if n else math.nan], dtype=torch.double),
        d(old),
    )
    return bool(B[0]), old, 1.0 if B[0] else old


def sign(x):
    return "zero" if x == 0 else "near" if abs(x) <= 1e-6 else "pos" if x > 0 else "neg"


def summarize(records, N, pop):
    b = 1 / (16 * N)
    B = [r for r in records if r["B"]]

    def calc(corr):
        scale = lambda r: b / (r["pi"] if corr else 1)
        out = dict(
            count=sum(scale(r) / b for r in B),
            recovered=sum(scale(r) * (1 - r["w3"]) for r in B),
        )
        for k in ["raw", "cap"]:
            z = [r[k]["M_anchor"] * (1 - r["w3"]) * scale(r) for r in B]
            out[k] = dict(
                positive=sum(x for x in z if x > 0),
                negative=sum(x for x in z if x < 0),
                net=math.fsum(z),
            )
        return out

    return dict(
        N=N,
        population=pop,
        measured=len(records),
        unmeasured=pop - len(records),
        empty=sum(r["n"] == 0 for r in records),
        B=len(B),
        measured_contribution=calc(False),
        stratified_estimate=calc(True),
        B_signs={
            k: dict(Counter(sign(r[k]["M_anchor"]) for r in B)) for k in ("raw", "cap")
        },
        flips=sum(
            {sign(r["raw"]["M_anchor"]), sign(r["cap"]["M_anchor"])} == {"pos", "neg"}
            for r in B
        ),
        B_h_saturated=sum(r["sat_h"] for r in B) / len(B) if B else None,
        B_y_outside=sum(r["outside"] for r in B) / len(B) if B else None,
    )
