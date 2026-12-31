from tools import *


def finite(t):
    check(bool(torch.isfinite(t).all()), "nonfinite")
    return t


def terms(z, t):
    return finite(bounded_kl(finite(z), finite(t), True, k=128, cap=0.06))


def full(z, ids):
    z = finite(z.float())
    return finite(z.gather(1, ids[:, None]).flatten() - torch.logsumexp(z, 1))


def gate(g, y, top):
    check(math.isfinite(g), "nonfinite gap")
    if abs(g) < 2:
        return None
    return (y, 1.0) if g >= 2 else (top, 2.5)


def strength(L, b):
    check(math.isfinite(L) and L >= 0 and b in (1.0, 2.5), "bad NLL")
    r = L / b
    if not r:
        return 0.0
    return math.exp(math.log(r) + 1.0 - r)


def reduce_loss(ell, w, N):
    check(
        N > 0 and w.shape == ell.shape and bool(((w >= 0) & (w <= 1)).all()), "weights"
    )
    return (ell * w.detach()).sum() / (16 * N)


def logits(net, items, coords):
    # Right padding never precedes a requested row. Limit the batch by total tokens.
    dev = next(net.parameters()).device
    width = max(map(len, items))
    ids = torch.tensor([a + [0] * (width - len(a)) for a in items], device=dev)
    h = net.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state
    sel = torch.tensor(coords, device=dev)
    return finite(net.get_output_embeddings()(h[sel[:, 0], sel[:, 1]]).float())


def groups(jobs, max_batch, limit=16384):
    start = 0
    while start < len(jobs):
        end = start + 1
        while (
            end < len(jobs)
            and end - start < max_batch
            and (end - start + 1) * (jobs[end][0] + 8) <= limit
        ):
            end += 1
        yield jobs[start:end]
        start = end


def decode(net, u, y, jobs, stats):
    live = list(jobs)
    for _ in range(7):
        if not live:
            break
        seq = [u + y[:t] + [a] + z for t, a, b, z in live]
        nxt = (
            logits(net, seq, [(j, len(q) - 1) for j, q in enumerate(seq)])
            .argmax(-1)
            .tolist()
        )
        check(len(nxt) == len(live), "incomplete teacher output")
        stats.update(greedy_forwards=1, decoded=len(nxt))
        keep = []
        for job, v in zip(live, nxt, strict=True):
            if v in EOS:
                stats["stop_token"] += 1
                if not job[3]:
                    stats["empty_first_eos"] += 1
            else:
                job[3].append(v)
                keep.append(job)
        live = keep
    return jobs


def score(net, x, y, jobs, w, stats):
    seq = []
    where = []
    ids = []
    for t, a, b, z in jobs:
        check(
            0 < len(z) <= 7 and a not in EOS and not EOS.intersection(z),
            "invalid suffix",
        )
        prompt = x + y[:t] + [a]
        where.extend((len(seq), len(prompt) - 1 + j) for j in range(len(z)))
        seq.append(prompt + z[:-1])
        ids += z
    if not ids:
        return
    m = logits(net, seq, where)
    nll = -full(m, torch.tensor(ids, device=m.device)).double()
    stats.update(score_forwards=1, scored=len(ids))
    off = 0
    for t, a, b, z in jobs:
        w[t] = strength(float(nll[off : off + len(z)].mean()), b)
        off += len(z)
    check(off == len(nll), "score receipt")


@torch.no_grad()
def prepare(net, row, chunk, batch_size=4, trace=None):
    x, u, y = row["x"], row["u"], row["y"]
    arm = row["arm"]
    mask = row["mask"]
    check(
        not set(row).intersection(
            ("cache", "cached_weights", "cached_logits", "gaps", "weights")
        ),
        "cache disabled",
    )
    check(
        arm in ARMS and len(y) == len(mask) and chunk > 0 and batch_size > 0,
        "probe input",
    )
    stats = Counter(
        {
            k: 0
            for k in "positive negative empty_anchor_eos empty_first_eos decoded scored greedy_forwards score_forwards eval_forwards replaced stop_token".split()
        }
    )
    w = [1.0] * len(y)
    head = net.get_output_embeddings()
    with isolated(net):
        net.eval()
        with net.disable_adapter():
            teach = hidden(net, u, y).detach()
        if arm == "F3":
            student = hidden(net, x, y).detach()
            stats["eval_forwards"] = 1
            for start in range(0, len(y), chunk):
                ts = [t for t in range(start, min(start + chunk, len(y))) if mask[t]]
                if not ts:
                    continue
                ids = torch.tensor([y[t] for t in ts], device=teach.device)
                tl = head(teach[ts])
                sl = head(student[ts])
                gaps = (full(tl, ids) - full(sl, ids)).tolist()
                top = tl.argmax(-1).tolist()
                del tl, sl
                active = []
                for t, g, k in zip(ts, gaps, top, strict=True):
                    branch = gate(g, y[t], k)
                    if trace is not None:
                        trace[t] = [g, None, []]
                    if branch is None:
                        continue
                    a, b = branch
                    z = []
                    if trace is not None:
                        trace[t] = [g, a, z]
                    stats["positive" if g >= 2 else "negative"] += 1
                    stats["replaced"] += int(a != y[t])
                    if a in EOS:
                        stats["empty_anchor_eos"] += 1
                    else:
                        active.append((t, a, b, z))
                for jobs in groups(
                    active, batch_size, max(1, 16384 - max(len(u), len(x)))
                ):
                    with net.disable_adapter():
                        decode(net, u, y, jobs, stats)
                    score(net, x, y, [v for v in jobs if v[3]], w, stats)
    vv = [v for v, m in zip(w, mask) if m]
    check(
        len(vv) == row["N"] > 0
        and stats["decoded"] == stats["scored"] + stats["stop_token"],
        "probe coverage",
    )
    stats.update(valid=len(vv), weight_sum=sum(vv), effective=sum(vv) / (16 * len(vv)))
    for v in vv:
        stats["weight_bin_" + str(min(int(v * 10), 10))] += 1
    return teach, torch.tensor(w, dtype=torch.float32, device=teach.device), stats


def backward(net, row, chunk, *, fault=False, unit_fixture=False, batch_size=4):
    check(
        net.training
        and not any(p.requires_grad for p in net.get_output_embeddings().parameters()),
        "mode/head",
    )
    t, w, stats = prepare(net, row, chunk, batch_size)
    if fault:
        raise InterruptedError("probe complete, before commit")
    if unit_fixture:
        check(not t.is_cuda and row.get("fixture") is True, "fixture only")
        w.fill_(1)
    student = hidden(net, row["x"], row["y"])
    leaf = student.detach().requires_grad_()
    head = net.get_output_embeddings()
    for start in range(0, len(w), chunk):
        v = [j for j in range(start, min(start + chunk, len(w))) if row["mask"][j]]
        if not v:
            continue
        with torch.no_grad():
            teacher = head(t[v])
        loss = reduce_loss(terms(head(leaf[v]), teacher), w[v], row["N"])
        loss.backward()
        stats["loss"] += float(loss.detach())
    student.backward(finite(leaf.grad))
    return stats
