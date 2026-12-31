"""Zero-update, bounded same-state probe. No optimizer or training dispatch."""

from tools import *
from portable import dump
from metrics import local, decide, summarize
import objective as op
import f4
from contextlib import nullcontext


def choose_slots(key, signals):
    groups = {
        k: sorted(
            (i for i, row in signals.items() if k * row["g"] >= 2),
            key=lambda i: hashlib.sha256(f"{key},{i},42".encode()).hexdigest(),
        )
        for k in (1, -1)
    }
    results = {}
    ids = []
    for k, values in groups.items():
        n = len(values)
        count = min(n, max(128, 256 - len(groups[-k])))
        results[str(k)] = dict(
            population=n,
            n=count,
            probability=count / n if n else None,
            selected=values[:count],
        )
        ids += values[:count]
    assert len(set(ids)) == len(ids) <= 256
    return results, sorted(ids)


def stamp(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return time.monotonic()


def peak(dev):
    return (
        dict(
            allocated=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
        )
        if dev.type == "cuda"
        else None
    )


def reset(dev):
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()


def gather(z, k):
    return z.gather(1, k[:, None])[:, 0]


def measures(z, t, y, fix=None):
    z, t = z.float(), t.float()
    check(bool(torch.isfinite(z).all() & torch.isfinite(t).all()), "bad logits")
    h = t.argmax(1)
    sz = z.logsumexp(1)
    tz = t.logsumexp(1)
    py = gather(z, y) - sz
    qy = gather(t, y) - tz
    g = qy - py
    j = t.topk(128, 1).indices if fix is None else fix
    s = z.gather(1, j)
    q = t.gather(1, j)
    a = torch.where(g >= 2, y, h)
    info = dict(
        y=y,
        h=h,
        a=a,
        g=g,
        py=py,
        qy=qy,
        ph=gather(z, h) - sz,
        qh=gather(t, h) - tz,
        outside=~(j == y[:, None]).any(1),
        tie=(t == t.max(1, keepdim=True).values).sum(1),
        cut_tie=(t == q[:, -1:]).sum(1) > (q == q[:, -1:]).sum(1),
    )
    for k, c in [("raw", None), ("cap", 0.06)]:
        grad, m, dh, sat = local(s, q, j, y, h, c)
        info[k + "_M_greedy"] = m
        info[k + "_M_anchor"] = torch.where(y == a, 0.0, m)
        info[k + "_dh"] = dh
        info[k + "_da"] = (grad * (j == a[:, None])).sum(1)
        info["sat_h"] = sat
    rows = [dict(zip(info, r)) for r in zip(*(v.tolist() for v in info.values()))]
    for row in rows:
        for key in ("cap", "raw"):
            row[key] = {
                k: row.pop(key + "_" + k) for k in ("M_anchor", "M_greedy", "dh", "da")
            }
        row["anchor"] = row["a"] if abs(row["g"]) >= 2 else None
    return rows, j, s, q


def full(net, row, points):
    x, u, y = row["x"], row["u"], row["y"]
    dev = next(net.parameters()).device
    tm = stamp(dev)
    hs = hidden(net, x, y)
    s1 = stamp(dev)
    with net.disable_adapter():
        ht = hidden(net, u, y)
    s2 = stamp(dev)
    head = net.get_output_embeddings()
    signals = {}
    held = {}
    counts = Counter()
    for l in range(0, len(y), 128):
        sl = slice(l, l + 128)
        z = head(hs[sl])
        t = head(ht[sl])
        rows, J, S, T = measures(z, t, torch.tensor(y[sl], device=dev))
        for j, v in enumerate(rows):
            i = l + j
            counts.update(
                valid=1,
                positive=int(v["g"] >= 2),
                negative=int(v["g"] <= -2),
                outside=int(v["outside"]),
                h_sat=int(v["sat_h"]),
            )
            if abs(v["g"]) >= 2:
                signals[i] = v
            if i in points:
                held[i] = (
                    v,
                    J[j : j + 1].clone(),
                    S[j].tolist(),
                    T[j].tolist(),
                    hs[i : i + 1].clone(),
                    ht[i : i + 1].clone(),
                )
        del z, t
    assert len(held) == len(points)
    return (
        signals,
        held,
        dict(
            counts,
            student_s=s1 - tm,
            teacher_s=s2 - s1,
            heads_and_metrics_s=stamp(dev) - s2,
        ),
    )


def cached(net, u, y, jobs, stats):
    # Per-probe teacher KV only. One new cache at each t, never crosses students or jobs.
    dev = next(net.parameters()).device
    for t, a, b, z in jobs:
        ids = u + y[:t] + [a]
        kv = None
        for _ in range(7):
            out = net.get_base_model().model(
                input_ids=torch.tensor([ids], device=dev),
                use_cache=True,
                past_key_values=kv,
            )
            kv = out.past_key_values
            check(kv is not None, "no KV")
            s = op.finite(
                net.get_output_embeddings()(out.last_hidden_state[0, -1:]).float()
            )
            tok = int(s.argmax(-1).item())
            stats.update(greedy_forwards=1, decoded=1, teacher_tokens=len(ids))
            if tok in EOS:
                stats.update(stop_token=1)
                break
            z.append(tok)
            ids = [tok]
        del kv, out


def probe(net, row, signals, ids, selection, kv=False):
    y, x, u = row["y"], row["x"], row["u"]
    dev = next(net.parameters()).device
    stats = Counter()
    records = []
    groups = []
    w = [1.0] * len(y)
    reset(dev)
    start = stamp(dev)

    def finish(t, z, L):
        v = signals[t]
        g = v["g"]
        a = v["anchor"]
        B, w3, w4 = decide(g, len(z), a, v["y"], v["qh"], v["ph"], v["py"], L)
        check(abs(w3 - w[t]) < 1.0e-12, "weight mismatch")
        pi = selection[str(1 if g >= 2 else -1)]["probability"]
        d = dict(v, t=t, n=len(z), z=list(z), L=L, w3=w3, w4=w4, B=B, pi=pi)
        d["p_anchor_slack"] = 0.2 - math.exp(v["py"] if a == v["y"] else v["ph"])
        d["directions"] = {
            arm: factor * v[k]["M_anchor"]
            for arm, factor, k in [
                ("F3-Clip", w3, "cap"),
                ("F3", w3, "raw"),
                ("F4", w4, "raw"),
                ("F4-cap-diagnostic", w4, "cap"),
            ]
        }
        records.append(d)

    for l in range(0, len(y), 128):
        active = []
        for t in ids:
            if not l <= t < l + 128:
                continue
            v = signals[t]
            a, b = op.gate(v["g"], y[t], v["h"])
            if a in EOS:
                finish(t, [], None)
            else:
                active.append((t, a, b, []))
        for jobs in op.groups(active, 4, max(1, 16384 - max(len(u), len(x)))):
            tic = stamp(dev)
            with net.disable_adapter():
                if kv:
                    cached(net, u, y, jobs, stats)
                else:

                    def observe(model, seq, coords):
                        stats.update(
                            teacher_tokens=sum(map(len, seq)),
                            teacher_padded=max(map(len, seq)) * len(seq),
                        )
                        return op.logits(model, seq, coords)

                    f4.bind(op.decode, logits=observe)(net, u, y, jobs, stats)
            mid = stamp(dev)
            means = []

            def record(L, b):
                means.append(L)
                return op.strength(L, b)

            scored = [job for job in jobs if job[3]]
            f4.bind(op.score, strength=record)(net, x, y, scored, w, stats)
            end = stamp(dev)
            groups.append(dict(slots=[j[0] for j in jobs], batch=len(jobs),
                               scored=len(scored), teacher_s=mid-tic, student_s=end-mid))
            stats.update(
                teacher_s=mid - tic,
                student_s=end - mid,
                student_tokens=sum(len(x) + t + len(z) for t, _, _, z in scored),
            )
            assert len(scored) == len(means)
            for t, _, _, z in jobs:
                finish(t, z, means.pop(0) if z else None)
    assert (
        sorted(r["t"] for r in records) == ids
        and stats["decoded"] == stats["scored"] + stats["stop_token"]
    )
    return dict(
        rows=records,
        groups=groups,
        stats=dict(stats, elapsed=stamp(dev) - start, peak=peak(dev)),
        unresolved=0,
    )


def single(net, tokens, teacher):
    dev = next(net.parameters()).device
    with net.disable_adapter() if teacher else nullcontext():
        h = (
            net.get_base_model()
            .model(input_ids=torch.tensor([tokens], device=dev), use_cache=False)
            .last_hidden_state
        )
        return net.get_output_embeddings()(h[0, -1:])


def compare(a, b, tol):
    discrete = {key: a[key] == b[key] for key in ("h", "y", "anchor", "z", "B", "n")}
    diffs = {}
    for k, limit in [
        ("py", "full_logp_abs"),
        ("qy", "full_logp_abs"),
        ("g", "full_logp_abs"),
        ("ph", "full_logp_abs"),
        ("qh", "full_logp_abs"),
        ("L", "nll_abs"),
        ("w3", "w_abs"),
        ("w4", "w_abs"),
    ]:
        x, y = a[k], b[k]
        err = abs(x - y) if x is not None and y is not None else (0 if x == y else None)
        diffs[k] = dict(error=err, ok=err is not None and err <= tol[limit])
    for mode in ("cap", "raw"):
        for m in ("M_anchor", "M_greedy"):
            d = abs(a[mode][m] - b[mode][m])
            diffs[mode + m] = dict(error=d, ok=d <= tol["M_abs"])
    return dict(
        discrete=discrete,
        errors=diffs,
        passed=all(discrete.values()) and all(x["ok"] for x in diffs.values()),
    )


def fixed(net, row, t, held, ref, tol):
    original, J, S, T, hs, ht = held
    head = net.get_output_embeddings()
    y = row["y"]
    out = {}
    base = dict(original, J=J[0].tolist(), S=S, T=T)
    if ref is not None:
        base.update(ref)
    else:
        base.update(n=0, L=None, z=[], B=False, w3=1.0, w4=1.0)
    out["main"] = base
    for name, s, q in [
        ("same_hidden_single_head", head(hs), head(ht)),
        (
            "single_prefix",
            single(net, row["x"] + y[:t], False),
            single(net, row["u"] + y[:t], True),
        ),
    ]:
        for label, force in [("fixed", J), ("reselected", None)]:
            (v,), j, sj, tj = measures(
                s, q, torch.tensor([y[t]], device=s.device), force
            )
            if label == "fixed":
                if v["anchor"] is not None:
                    pick = {str(1 if v["g"] >= 2 else -1): dict(probability=1.0)}
                    suffix = probe(net, row, {t: v}, [t], pick)["rows"][0]
                else:
                    suffix = dict(z=[], n=0, L=None, B=False, w3=1.0, w4=1.0)
            v.update({k: suffix[k] for k in ("z", "n", "L", "B", "w3", "w4")})
            v.update(
                J=j[0].tolist(),
                S=sj[0].tolist(),
                T=tj[0].tolist(),
                diff_J=len(set(j[0].tolist()) ^ set(base["J"])),
            )
            v["comparison"] = compare(base, v, tol)
            out[name + "_" + label] = v
    return out


def identity(net):
    sig = hashlib.sha256()
    for name, p in net.named_parameters():
        assert p.grad is None
        sig.update(str((name, p._version, p.shape, p.dtype, p.requires_grad)).encode())
        for piece in p.detach().reshape(-1).split(8388608):
            sig.update(piece.view(torch.uint8).cpu().numpy())
    return sig.hexdigest()


@torch.no_grad()
def run(net, samples, targets, tol, dest, benchmark=False):
    net.eval()
    dev = next(net.parameters()).device
    before = identity(net)
    summary = {}
    states = [torch.get_rng_state(), random.getstate(), np.random.get_state()]
    if dev.type == "cuda":
        device_rng = torch.cuda.get_rng_state()
    for name, row in samples.items():
        points = targets[name]
        reset(dev)
        signals, held, main = full(net, row, points)
        main["peak"] = peak(dev)
        selection, ids = choose_slots(row["key"], signals)
        # Targeted checks are separately recorded, never counted as sampled estimates.
        dump(
            dest / (name + "-selection.json"),
            dict(selection=selection, main=main, points=points),
        )
        try:
            ref = probe(net, row, signals, ids, selection)
            lookup = {x["t"]: x for x in ref["rows"]}
            summary[name] = dict(
                main=main,
                reference=ref["stats"],
                summary=summarize(ref["rows"], row["N"], len(signals)),
                unresolved=0,
            )
            dump(dest / (name + "-reference.json"), ref)
            if benchmark:
                opt = probe(net, row, signals, ids, selection, True)
                by = {x["t"]: x for x in opt["rows"]}
                pairs = {str(i): compare(lookup[i], by[i], tol) for i in ids}
                summary[name]["kv"] = dict(
                    stats=opt["stats"],
                    pairs=len(ids),
                    passed=sum(z["passed"] for z in pairs.values()),
                    default=False,
                )
                dump(dest / (name + "-kv.json"), dict(opt, pairs=pairs))
            fixed_rows = {}
            for i in points:
                rowref = lookup.get(i)
                if i in signals and rowref is None:
                    rowref = probe(net, row, signals, [i], selection)["rows"][0]
                fixed_rows[str(i)] = fixed(net, row, i, held[i], rowref, tol)
            dump(dest / (name + "-targets.json"), fixed_rows)
            summary[name]["target_checks"] = {
                k: {
                    label: r["comparison"]["passed"]
                    for label, r in v.items()
                    if label != "main"
                }
                for k, v in fixed_rows.items()
            }
            if not summary[name]["summary"]["B"]:
                summary[name]["candidate_evidence"] = "NO_INFORMATION"
        except BaseException as exc:
            dump(
                dest / (name + "-technical.json"),
                dict(
                    error=type(exc).__name__,
                    coverage="see sealed reference if present",
                    pending_if_no_receipt=ids,
                ),
            )
            raise
    assert (
        before == identity(net)
        and torch.equal(states[0], torch.get_rng_state())
        and states[1] == random.getstate()
        and np.array_equal(states[2][1], np.random.get_state()[1])
    )
    if dev.type == "cuda":
        assert torch.equal(device_rng, torch.cuda.get_rng_state())
    dump(
        dest / "g0.json",
        dict(
            samples=summary,
            params=before,
            rng_unchanged=True,
            updates=0,
            device=dev.type,
        ),
    )
    return summary
