"""CPU acceptance of the actual six-arm dispatch, projection and recovery chain."""

from zero import *
from tiny import Network, reject, same
from fractions import Fraction
from portable import dump
from reference import audit_row
import numpy as np, statistics


def static(plan):
    doc = plan.lock
    checked(plan.root / "consumption.json", doc["reference"])
    refs = {(r["arm"], r["key"]): r for r in read(plan.root / "consumption.json")}
    assert len(refs) == 5888
    arms = {a: Data(plan, a) for a in ARMS}
    seen = set()
    qids = set()
    changed = set()
    varied = set()
    nat = []
    long = []
    per = {a: Counter() for a in ARMS}
    ch = 0
    for step, qs in enumerate(doc["batches"], 1):
        loaded = plan.rows(step)
        for q in qs:
            assert q not in qids
            qids.add(q)
            if (
                len({dig(r["options"]["frontier"]) for r in loaded if r["qid"] == q})
                > 1
            ):
                varied.add(q)
        for r in loaded:
            k = r["key"]
            assert k not in seen
            seen.add(k)
            if r["options"]["dag"] == r["options"]["frontier"]:
                continue
            changed.add(r["qid"])
            ch += 1
            score = -max(len(r["x"]), len(r["options"]["frontier"])) - r["N"] - 7
            (nat if r["eos"] else long).append(
                (r["N"] if r["eos"] else score, dig(k.encode()), r["qid"], k)
            )
        for arm, provider in arms.items():
            batch = consume(provider.batch(step, loaded), lambda x: x)
            src = arm if arm in ("F0", "F1", "F2") else "F3"
            total = []
            for j, r in enumerate(batch):
                ref = refs[src, r["key"]]
                assert ref["arm"] == src
                w = audit_row(
                    dict(r, arm="F4"), dict(ref, arm="F3"), step, j, qs[j // 8], 128
                )
                total.append(w)
                assert alignment(r) == ref["align"]
                if arm in ("F3", "F4", "F3-Clip"):
                    assert ref["u"] == refs["F2", r["key"]]["u"]
                per[arm].update(rows=1, positions=r["N"], blocks=(r["N"] + 127) // 128)
            assert set(total) == {Fraction(1, 16)} and sum(total[:8]) == sum(
                total[8:]
            ) == Fraction(1, 2)
            per[arm].update(steps=1, base=int(sum(total)), real_updates=0)
    summary = [
        len(qids),
        len(seen),
        ch,
        len(changed),
        len(varied),
        doc["summary"]["nodes"],
        doc["summary"]["judgments"],
    ]
    assert summary == [184, 1472, 1091, 155, 65, 798, 6384]
    assert all(
        c["positions"] == 7171001 and c["base"] == c["steps"] == 92
        for c in per.values()
    )
    q1 = statistics.quantiles([r[0] for r in nat], n=4, method="inclusive")[0]
    s = min(nat, key=lambda z: (abs(z[0] - q1), z[1]))
    l = min(r for r in long if r[2] != s[2])
    assert [r["key"] for r in doc["selected"]] == [s[-1], l[-1]]
    for r in doc["selected"]:
        item = arms["F3"].batch(r["step"])
        a = next(v for v in item if v["key"] == r["key"])
        assert (
            a["qid"] == r["qid"]
            and a["slot"] == r["slot"]
            and dig(a["y"]) == r["native_sha"]
            and dig(a["u"]) == r["prompt_sha"]["F3"]
            and dig(a["x"]) == r["student"]
            and dig(bytes(a["mask"])) == r["mask_sha"]
        )
    return dict(
        arms=per,
        questions=len(qids),
        changed_questions=len(changed),
        changed_answers=ch,
        varied=len(varied),
        nodes=798,
        judgments=6384,
        q1=q1,
    )


class Toy:
    synthetic = True

    def __init__(self, plan, arm, empty=False):
        self.arm = arm
        self.spec = plan.arms[arm].copy()
        self.cfg = dict(plan.lock["config"], **self.spec)
        self.lock = dict(batches=[[f"toy{i*2}", f"toy{i*2+1}"] for i in range(92)])
        self.pin = dig(["synthetic_only", plan.id, arm, empty])
        self.empty = empty

    def batch(self, n):
        result = []
        for i in range(16):
            y = [1] if self.empty else [[0, 0], [0], [1], [0, 1]][(n + i) % 4]
            u = {"F0": [4, 5, 6], "F1": [4, 6]}.get(self.arm, [4])
            result.append(
                dict(
                    x=[3],
                    u=u,
                    y=y,
                    N=len(y),
                    mask=[1] * len(y),
                    arm=self.arm,
                    rank=i % 4,
                    slot=i % 8,
                    key=f"toy{n}-{i}",
                    qid=self.lock["batches"][n - 1][i // 8],
                    fixture=True,
                )
            )
        return result


def recovery(plan, arm, folder):
    assert folder.name == "synthetic_only"

    def job(tag, fault=None):
        return Engine(Toy(plan, arm), Network(), folder / arm / tag, fault=fault)

    a = job("full")
    a.run()
    h = job("split")
    h.run(through=46)
    bad = job("split", (47, 0, 0))
    try:
        bad.run(resume=True)
    except InterruptedError:
        assert (
            bad.state.version == h.state.version
            and bad.state.updates == 46
            and not (bad.root / "step-047").exists()
        )
    else:
        raise AssertionError("no interruption")
    b = job("split")
    end = b.run(resume=True)
    assert (
        b.net.calls[: len(bad.net.calls)] == bad.net.calls
        and b.state.history == a.state.history
    )
    assert (
        b.state.version == a.state.version
        and same(b.opt.state_dict(), a.opt.state_dict())
        and same(a.state.streams, b.state.streams)
    )

    def receipts(job):
        return [
            read(job.root / f"step-{i:03}/commit.json")["state"] for i in range(1, 93)
        ]

    hs = receipts(a)
    assert len(set(hs)) == 92 and hs == receipts(b)
    for i in (46, 47, 92):

        def packet(j):
            return torch.load(
                j.root / f"step-{i:03}/state.pt", map_location="cpu", weights_only=True
            )

        assert same(packet(a), packet(b))
    for patch in [
        dict(arm="F0" if arm != "F0" else "F4"),
        dict(term_cap=None if arm == "F3-Clip" else 0.06),
        dict(plan="stale"),
    ]:
        with Journal(b.root, b.ident | patch) as journal:
            reject(lambda: journal.load(True))
    last = job("split")
    assert (
        last.run(resume=True) == end and not last.net.calls and last.state.updates == 92
    )
    assert last.opt.param_groups[0]["lr"] == 0
    for i, r in enumerate(a.state.history):
        assert (
            r["lr"] == 5e-6 * (92 - i) / 92
            and r["updates"] == i + 1
            and r["clipped"] == int(r["clip"] > 0.1)
        )
        assert bool(r["scored"]) == (arm in ("F3", "F4", "F3-Clip"))
    totals = Counter()
    for r in a.state.history:
        totals.update(r)
    assert totals["valid"] == 92 * 24
    result = dict(
        arm=arm,
        states=hs,
        matched=92,
        interrupt=47,
        reentry=0,
        final=a.state.version,
        scored=totals["scored"],
        clip_count=totals["clipped"],
        B=totals["B"],
        restored_base=totals["applied_restored_base"],
        last=a.state.history[-1],
    )
    dump(folder / (arm + ".json"), result)
    shutil.rmtree(folder / arm)
    print(arm, "resume PASS", len(hs), flush=True)
    return result


def numerics(plan, folder):
    import gate_tests as tests
    from reference import analytic
    from metrics import local
    from unittest.mock import patch

    near = tests.near
    cases = tests.boundaries()
    engineering = tests.engineering()
    for cfg in [
        {},
        dict(expected("F0"), term_cap=0),
        dict(expected("F4"), term_cap=0.06),
        dict(expected("F3-Clip"), term_cap=None),
        dict(expected("F3"), arm="F5"),
        {k: v for k, v in expected("F3").items() if k != "term_cap"},
    ]:
        reject(lambda: parse(cfg))
    reject(lambda: terms(torch.empty(0, 128), torch.empty(0, 128), expected("F2")))
    rng = np.random.default_rng(42)
    examples = []
    for h in [0.950, 0.970, 0.979]:
        x = (
            torch.tensor([[0.8, 0.15] + [0.05 / 126] * 126], dtype=torch.double)
            .log()
            .requires_grad_()
        )
        t = torch.tensor(
            [[0.02, h] + [(0.98 - h) / 126] * 126], dtype=torch.double
        ).log()
        row = dict(h=h)
        for arm, mode in [("F3", "raw"), ("F3-Clip", "cap")]:
            cfg = expected(arm)
            g = torch.autograd.grad(terms(x, t, cfg).sum(), x)[0][0]
            _, ref, _ = analytic(x.detach()[0], t[0], np.arange(128), cfg["term_cap"])
            near("example_grad", g, ref)
            row[mode] = dict(da=float(g[1]), M=float(g[0] - g[1]))
            near("example_M", row[mode]["M"], ref[0] - ref[1])
        examples.append(row)
    z = torch.tensor([0.059, 0.06, 0.061], requires_grad=True)
    assert torch.autograd.grad(z.clamp_max(0.06).sum(), z)[0].tolist() == [1, 1, 0]
    s = rng.normal(0, 0.12, (6, 159)).astype("f")
    t = s + rng.normal(0, 0.12, s.shape).astype("f")
    s[0, 0] = 7
    t[0, 1] = 8
    t[0, 0] = -40
    t[2] = 0  # J boundary tie. Hold the actual selected IDs fixed.
    s[4, 1] = 12
    t[4, 2] = 10
    s[5, 0] = -900
    t[5, 0] = 900
    idx = torch.tensor(t).topk(128, 1).indices.numpy()
    assert 0 not in idx[0]
    for arm in ARMS:
        cfg = plan.arms[arm]
        cap = cfg["term_cap"]
        refs = [analytic(a, b, j, cap) for a, b, j in zip(s, t, idx)]
        assert any(v[2] for v in refs) and any(not v[2] for v in refs)
        for block in (1, 2, 6):
            x = torch.tensor(s, requires_grad=True)
            q = torch.tensor(t, requires_grad=True)
            ell = torch.cat(
                [
                    terms(x[i : i + block], q[i : i + block], cfg)
                    for i in range(0, 6, block)
                ]
            )
            grad, other = torch.autograd.grad(ell.sum(), (x, q), allow_unused=True)
            assert other is None and grad[0, 0] == 0
            near("term_" + str(cap), ell, [v[0] for v in refs])
            near("gradient_" + str(cap), grad, np.stack([v[1] for v in refs]))
            if arm == "F3-Clip":
                old = op.terms(x, q)
                assert torch.equal(old, ell) and torch.equal(
                    torch.autograd.grad(old.sum(), x)[0], grad
                )
        if arm not in ("F3", "F3-Clip"):
            continue
        fp = torch.tensor(s, dtype=torch.double, requires_grad=True)
        J = torch.tensor(idx)
        lp = fp.gather(1, J).log_softmax(1)
        lq = torch.tensor(t, dtype=torch.double).gather(1, J).log_softmax(1)
        r = lq.exp() * (lq - lp)
        refgrad = torch.autograd.grad(
            (r if cap is None else r.clamp_max(cap)).sum(), fp
        )[0]
        near("fp64_grad", refgrad, np.stack([v[1] for v in refs]), "fp64")
        for i in range(5):
            d = []
            for j in range(159):
                u = s[i].astype(float)
                v = u.copy()
                u[j] += 1.0e-5
                v[j] -= 1.0e-5
                d.append(
                    (
                        analytic(u, t[i], idx[i], cap)[0]
                        - analytic(v, t[i], idx[i], cap)[0]
                    )
                    / 2.0e-5
                )
            near("finite_difference", d, refs[i][1], "fp64")
        ss = torch.tensor(s).gather(1, J)
        tt = torch.tensor(t).gather(1, J)
        y = torch.tensor([0, 0, 1, 2, 1, 0])
        h = torch.tensor(t).argmax(1)
        gr, M, dh, _ = local(ss, tt, J, y, h, cap)
        near("M", M, refgrad[range(6), y] - refgrad[range(6), h], "fp64")
        near("dh", dh, refgrad[range(6), h], "fp64")
        assert local(ss, tt, J, y, y, cap)[1].abs().max() == 0
    unchanged = []
    increments = []
    for values, chunk, positive in [
        ([0] * 257, 128, False),
        ([1] * 4, 1, True),
        ([0, 0, 0, 1, 2, 0], 2, False),
    ]:
        unchanged.append(tests.compare(values, chunk, positive=positive))
        out = []
        for arm in ("F3", "F4", "F3-Clip"):
            net = Network()
            if positive:
                with torch.no_grad():
                    net.head.weight[1, 0] -= 1
            orig = tests.fixture(values, arm)
            _, w, stat = prepare(net, orig, chunk, 4, expected(arm))
            out.append((net.calls, w, stat))
        x, y, z = out
        assert x[0] == y[0] == z[0] and torch.equal(x[1], z[1])
        assert all(
            x[2][k] == y[2][k] == z[2][k]
            for k in [
                "decoded",
                "scored",
                "greedy_forwards",
                "score_forwards",
                "positive",
                "negative",
            ]
        )
        assert int((y[1] != x[1]).sum()) == x[2]["B"] == unchanged[-1]["B"]
        increments.append([0, 0, 0])
    # Same training dropout, pre-clip gradients on the independent LoRA path.
    for chunk in [1, 2, 128]:
        row = tests.fixture([0, 0, 1, 2, 0, 0], mask=[1, 1, 1, 1, 0, 1])

        def go(a):
            m = Network()
            r = dict(row, arm=a)
            stats = backward(m, r, chunk, expected(a))
            assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
            return torch.cat([p.grad.flatten() for p in parameters(m)]), stats, m.calls

        g3, a, c3 = go("F3")
        g4, b, c4 = go("F4")
        assert a["B"] == b["B"] == 3 and c3 == c4
        m = Network()
        teacher, w, _ = op.prepare(m, dict(row, arm="F3"), chunk)
        assert not w.requires_grad and not teacher.requires_grad
        student = hidden(m, row["x"], row["y"])
        ids = [0, 1, 5]
        z = m.head(student[ids]).double()
        t = m.head(teacher[ids]).double()
        values, J = t.topk(128, 1)
        lq = values.log_softmax(1)
        lp = z.gather(1, J).log_softmax(1)
        ref = ((lq.exp() * (lq - lp)).sum(1) * (1 - w[ids].double())).sum() / (
            16 * row["N"]
        )
        ref.backward()
        dg = torch.cat([p.grad.flatten() for p in parameters(m)])
        near("parameter_gradient", g4 - g3, dg)
        near("delta_loss", b["loss"] - a["loss"], ref)
        assert dg.abs().max() > 0
    bad = torch.tensor([0.1, 0.4])
    fake = torch.tensor([1.0, 3.0])
    assert not torch.isclose(
        op.reduce_loss(fake, bad, 2), (fake * bad).sum() / (16 * bad.sum())
    )
    one = []
    for empty in (True, False):
        models = []
        for arm in ("F3", "F4", "F3-Clip", "legacy"):
            m = Network()
            if empty:
                with torch.no_grad():
                    m.head.weight[1, 0] -= 1
            data = Toy(plan, arm if arm != "legacy" else "F3", empty)
            job = (legacy.ZeroTrainer if arm == "legacy" else Engine)(data, m, folder)
            calls = []
            orig_clip = torch.nn.utils.clip_grad_norm_
            orig_step = job.opt.step

            def clip(ps, max_norm, **kw):
                assert (
                    len(m.calls) > 0
                    and max_norm == 0.1
                    and job.state.updates == 0
                    and not calls
                )
                calls.append("clip")
                return orig_clip(ps, max_norm, **kw)

            def step(*args, **kw):
                assert (
                    calls == ["clip"]
                    and torch.linalg.vector_norm(
                        torch.cat([p.grad.flatten() for p in job.ps])
                    )
                    <= 0.10001
                )
                calls.append("step")
                return orig_step(*args, **kw)

            job.opt.step = step
            with patch.object(torch.nn.utils, "clip_grad_norm_", clip):
                job.batch(job.state.version)
            assert calls == ["clip", "step"]
            models.append(job)
        for i, j, eq in [(0, 1, empty), (2, 3, True)]:
            x, y = models[i], models[j]
            assert (
                (x.state.version == y.state.version) == eq
                and same(x.opt.state_dict(), y.opt.state_dict()) == eq
                and same(x.state.streams, y.state.streams)
            )
            assert (
                x.net.calls == y.net.calls
                and (x.state.history[0]["loss"] == y.state.history[0]["loss"]) == eq
            )
        one.append([j.state.history[0]["loss"] for j in models])
    return dict(
        errors=tests.errors,
        synthetic=examples,
        threshold=[1, 1, 0],
        boundaries=cases,
        faults=engineering,
        ops=unchanged,
        increments=increments,
        one_step=one,
    )


def synthetic_probe(plan, folder):
    from types import SimpleNamespace
    import g0

    class CachedNetwork(Network):
        def model(self, input_ids, use_cache=False, past_key_values=None,
                  attention_mask=None, position_ids=None):
            if not use_cache:
                assert past_key_values is None
                return super().model(input_ids, False)
            assert (
                not self.enabled and not self.training and not torch.is_grad_enabled()
            )
            if past_key_values is not None:
                assert input_ids.shape[1] == 1
                tokens = torch.cat([past_key_values, input_ids], 1)
            else:
                assert attention_mask is position_ids is None
                tokens = input_ids
                assert (tokens[:, 0] == 4).all()
            h = super().model(tokens, False).last_hidden_state
            return SimpleNamespace(
                last_hidden_state=h[:, -input_ids.shape[1] :],
                past_key_values=tokens.clone(),
            )

    m = CachedNetwork()
    with torch.no_grad():
        m.head.weight[1, 0] -= 1.0
        m.head.weight[3, 1] = -3.5
    samples = {}
    for name, y in [
        ("short", [0, 0, 0, 1, 2, 0]),
        ("long", [0, 3, 0, 0, 3, 2, 0, 1, 0]),
    ]:
        samples[name] = dict(
            x=[3], u=[4], y=y, N=len(y), mask=[1] * len(y), key="toy" + name
        )
    cases = {"short": [1], "long": [1, 4]}
    out = g0.run(m, samples, cases, plan.lock["tolerances"], folder, True)
    for name, v in out.items():
        assert v["kv"]["passed"] == v["kv"]["pairs"] > 0 and all(
            all(d.values()) for d in v["target_checks"].values()
        )
        assert v["kv"]["stats"]["teacher_tokens"] < v["reference"]["teacher_tokens"]
        assert v["summary"]["B"] > 0
        r = read(folder / (name + "-reference.json"))["rows"]
        for z in r:
            if z["g"] >= 2:
                assert (
                    z["a"] == z["y"]
                    and z["raw"]["M_anchor"] == z["cap"]["M_anchor"] == 0
                )
    assert any(z["h"] != z["a"] and z["g"] >= 2 for z in r)
    # Future suffixes and adapter changes must not affect an earlier cached teacher branch.
    with torch.no_grad(), m.disable_adapter():
        z = []
        for after in ([0, 1], [1, 3]):
            jobs = [(1, 1, 2.5, [])]
            g0.cached(m, [4], [0] + after, jobs, Counter())
            z.append(jobs[0][-1])
        assert z[0] == z[1]
    for pos, neg in [(300, 300), (5, 301), (310, 0), (0, 0)]:
        rows = {i: {"g": 2 if i < pos else -2} for i in range(pos + neg)}
        ss, ids = g0.choose_slots("key", rows)
        assert len(ids) == min(pos + neg, 256) and len(ids) == len(set(ids))
        for k, v in ss.items():
            selected = sorted(
                (i for i in rows if rows[i]["g"] * int(k) > 0),
                key=lambda i: dig(f"key,{i},42".encode()),
            )
            assert v["selected"] == selected[: v["n"]] and (
                not selected or v["probability"] == v["n"] / len(selected)
            )
    return {
        k: dict(
            pairs=v["kv"]["pairs"],
            matched=v["kv"]["passed"],
            target_checks=v["target_checks"],
        )
        for k, v in out.items()
    }
