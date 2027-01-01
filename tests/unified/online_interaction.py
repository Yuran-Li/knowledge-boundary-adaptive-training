"""CPU analytical controls and independent optimizer/gradient references."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from types import SimpleNamespace

import torch

from research.scientific_config import resolve
from src.kbat.online_f2.branch import Branch, Config
from src.kbat.online_f2.interaction import coefficients, geometry, moment_step
from src.kbat.science.batch import Routing


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.manual_seed(42)
    rec, plan = resolve("m1-f")
    p = SimpleNamespace(wrapper=plan["recipe"]["wrapper"])
    for m, z in [(0, 0), (0, 3), (4, 0), (1, 1), (8, 2), (3, 5)]:
        tags = list(
            "10U0U111" * m
            + "00000000" * z
            + "F0000000"
            + "UUUUUUUU"
            + "11111111" * (14 - m - z)
        )
        answers = [[1] * (i % 7 + 1) for i in range(128)]
        route = Routing.bind(rec, [([2], [4])] * 16, answers, tags)
        ab = coefficients(m, z, 0.5)
        for name in ("native_joint", "separate", "preserve_grpo"):
            b = Branch(
                Config(
                    "full_solution", 2, 5e-6, 128, coefficient=0.5, normalization=name
                ),
                {},
                p,
            )
            new, _ = b.transform(
                dict(step=1, ids=list(range(16))),
                route,
                list(range(128)),
                answers,
                plan["recipe"],
            )
            assert bool(new.jobs) == bool(m + z)
            v = torch.tensor([1.0, 2.0], dtype=torch.double, requires_grad=True)
            total = 0 * v.sum()
            for j, _, _, y, w in new.jobs:
                loss = v[0] if isinstance(w, tuple) else v[1] * w["online_forward"]
                total += loss.expand(len(y)).mean() / new.denominators[j]
            actual = torch.autograd.grad(total, v)[0]
            torch.testing.assert_close(actual, torch.tensor(ab[name], dtype=v.dtype))
            assert abs(total.item() - (ab[name][0] + 2 * ab[name][1])) < 1e-10
        if m:
            assert all(
                abs(x - y * m / (m + z)) < 1e-12
                for x, y in zip(ab["native_joint"], ab["rescaled"])
            )
        else:
            assert "rescaled" not in ab
    assert coefficients(8, 2, 0)["native_joint"] == (0.8, 0.0) and coefficients(
        8, 2, 0
    )["pure"] == (1, 0)
    for seed in range(5):
        g, d = torch.randn(2, 4096, dtype=torch.double)
        d -= g * 0.5
        for a, b in coefficients(7, 2, seed / 4).values():
            v = g * a + d * b
            r = geometry(g @ g, d @ d, g @ d, a, b)
            assert (
                abs(r["R_G"] - (v @ g) / (g @ g)) < 1e-11
                and abs(r["distance"] - (v - g).norm()) < 1e-9
            )
            assert abs(r["cos"] - torch.cosine_similarity(v, g, dim=0)) < 1e-10
            x = torch.nn.Parameter(torch.randn(4096))
            opt = torch.optim.AdamW([x], lr=5e-6, weight_decay=0.0, foreach=False)
            for _ in range(3):
                x.grad = torch.randn_like(x)
                opt.step()
            x.grad = v.float()
            norm = torch.nn.utils.clip_grad_norm_([x], 0.1, error_if_nonfinite=True)
            torch.testing.assert_close(
                x.grad, v.float() * min(1.0, 0.1 / (norm + 1e-6))
            )
            s = opt.state[x]
            start = x.detach().clone()
            m0 = s["exp_avg"].clone()
            v0 = s["exp_avg_sq"].clone()
            d1 = moment_step(start, x.grad, m0, v0, 3, opt.param_groups[0])
            assert (
                torch.equal(m0, s["exp_avg"])
                and torch.equal(v0, s["exp_avg_sq"])
                and torch.equal(start, x)
            )
            opt.step()
            torch.testing.assert_close(d1, x - start, atol=1e-10, rtol=1e-6)
    from src.kbat.online_f2.interaction import compare, effective

    a, b = torch.randn(3, 5), torch.randn(7, 3)
    da, db = torch.randn_like(a), torch.randn_like(b)
    measured = effective(torch.cat([da.flatten(), db.flatten()]), [a, b], 2.0)
    assert abs(measured - 2 * float(((b + db) @ (a + da) - b @ a).norm())) < 1e-5
    ps = [a, b]
    grads = dict(G=torch.randn(36), A=torch.randn(36), B=torch.randn(36))
    mo = [torch.randn_like(x) * 0.005 for x in ps]
    va = [torch.rand_like(x) * 0.0001 for x in ps]
    original = [x.clone() for x in ps + mo + va]
    group = dict(lr=5e-6, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    vectors, rows = compare(
        grads,
        ps,
        mo,
        va,
        3,
        group,
        dict(source="m1f", step=4, M=3, Z=5),
        [0, 0.1, 0.25, 0.5, 1],
    )
    assert len(vectors) == 2 and len(rows) == 50
    for row in rows:
        g, d = grads["G"].double(), grads[row["method"]].double()
        joined = g * row["a"] + d * row["b"]
        if row["equal"]:
            unit_d = d / d.norm() * g.norm()
            expect = {
                "native_joint": (3 * g + 5 * unit_d) / 8,
                "separate": g + unit_d,
                "preserve_grpo": g + 5 * unit_d / 8,
            }
            torch.testing.assert_close(
                joined, expect[row["scheme"]], rtol=1e-6, atol=1e-6
            )
        assert abs((joined @ g) / (g @ g) - row["R_G"]) < 1e-6
        assert abs((joined @ d) / (d @ d) - row["R_D"]) < 1e-6
        assert (
            abs((joined * (0.1 / (joined.norm() + 1e-6))).norm() - row["clipped_norm"])
            < 1e-6
        )
    for x, y in zip(ps + mo + va, original, strict=True):
        assert torch.equal(x, y)
    print(
        "PASS denominators, G8 masks, empty cases, lambda zero, Gram, clipping and independent AdamW"
    )


if __name__ == "__main__":
    main()
