"""Bounded paired diagnostic. Only invoked in the authorized single-device child."""

import gc
import weakref

import torch

import g0
import zero
from portable import dump, require
from tools import flat, parameters

# Zero-based positions after the trainer's stable logical-rank grouping.
SLOTS = {1: (5, 0), 2: (5, 7, 8), 3: (1, 7, 15)}


def measure(net, data, row, device):
    observed = []
    refs = []

    def watch(module, args, out):
        if getattr(out, "past_key_values", None) is not None:
            refs.append(weakref.ref(out.past_key_values))

    hook = net.get_base_model().model.register_forward_hook(watch)
    try:
        g0.reset(device)
        before = torch.cuda.memory_allocated()
        start = g0.stamp(device)
        teach, w, stats = zero.prepare(
            net,
            row,
            data.cfg["logits_chunk"],
            4,
            data.spec,
            observed,
            probe_engine=data.probe_engine,
        )
        elapsed = g0.stamp(device) - start
        peak = g0.peak(device)
    finally:
        hook.remove()
    del teach, w
    (p,) = observed
    teacher_s = stats["teacher_probe_s"]
    report = dict(
        stats=stats,
        elapsed=elapsed,
        peak=peak,
        before=before,
        cache_calls=len(refs),
        valid_per_s=row["N"] / elapsed,
        decoded_per_s=stats["decoded"] / teacher_s if teacher_s else None,
    )
    state = dict(
        signals=p.signals,
        steps=p.steps,
        suffixes=p.suffixes,
        meta=p.meta,
        w3=p.w3.tolist(),
        w4=p.w4.tolist(),
    )
    del p, observed
    gc.collect()
    g0.stamp(device)
    report.update(
        after=torch.cuda.memory_allocated(), live=sum(r() is not None for r in refs)
    )
    require(
        not report["live"]
        and len(refs) == (stats["greedy_forwards"] if data.probe_engine == "kv" else 0),
        "cache lifecycle",
    )
    return state, report


def delta(a, b):
    return float((a - b).abs().max())


def run(net, root, dest):
    dev = next(net.parameters()).device
    datasets = {
        mode: zero.Data(zero.Plan(root, probe_engine=mode), "F4")
        for mode in ("reference", "kv")
    }
    pairs = []
    for step, slots in SLOTS.items():
        rows = sorted(datasets["reference"].batch(step), key=lambda r: r["rank"])
        for i in slots:
            rec = dict(step_input=step, rank_order_index=i, valid=rows[i]["N"])
            states = {}
            for mode in (
                list(datasets) if len(pairs) % 2 == 0 else list(reversed(datasets))
            ):
                states[mode], rec[mode] = measure(net, datasets[mode], rows[i], dev)
            a, b = states["reference"], states["kv"]
            rec["prefix_lengths"] = sorted(
                len(rows[i]["u"]) + t + 1 for t in a["steps"]
            )
            rec["max_g_delta"] = max(
                abs(v[-1] - b["signals"][t][-1]) for t, v in a["signals"].items()
            )
            rec["max_nll_delta_common"] = max(
                (
                    abs(v[1] - b["meta"][t][1])
                    for t, v in a["meta"].items()
                    if v[1] is not None
                    and t in b["meta"]
                    and b["meta"][t][1] is not None
                ),
                default=None,
            )
            rec["trigger_changes"] = sorted(a["meta"].keys() ^ b["meta"].keys())
            rec["equal"] = {k: a[k] == b[k] for k in a}
            rec["max_weight_delta"] = {
                k: max(abs(x - y) for x, y in zip(a[k], b[k], strict=True))
                for k in ("w3", "w4")
            }
            rec["suffix_changes"] = sorted(
                t
                for t in a["suffixes"].keys() | b["suffixes"].keys()
                if a["suffixes"].get(t) != b["suffixes"].get(t)
            )
            rec["B_changes"] = sorted(
                t
                for t in a["meta"].keys() | b["meta"].keys()
                if a["meta"].get(t, (0, None, False))[2]
                != b["meta"].get(t, (0, None, False))[2]
            )
            pairs.append(rec)
    dump(dest / "paired_probes.json", dict(state="B0", rows=pairs))
    updates, diffs = paired_update(net, datasets, dest)
    dump(
        dest / "paired_step.json",
        dict(
            updates=updates,
            diffs=diffs,
            exact=all(all(row["equal"].values()) for row in pairs)
            and diffs["streams_equal"]
            and all(diffs[k] == 0 for k in ("grad", "theta", "loss")),
        ),
    )


def paired_update(net, datasets, dest):
    # Each optimizer starts at the same initial state, using fresh logical streams.
    dev = next(net.parameters()).device
    ps = parameters(net)
    initial = [p.detach().to("cpu", copy=True) for p in ps]
    updates = {}
    for mode, data in datasets.items():
        with torch.no_grad():
            for p, saved in zip(ps, initial, strict=True):
                p.copy_(saved)
        net.zero_grad(set_to_none=True)
        engine = zero.Engine(data, net, dest / mode)
        start = g0.stamp(dev)
        engine.batch(engine.state.version)
        elapsed = g0.stamp(dev) - start
        h = engine.state.history[-1]
        require(engine.state.updates == 1, "single update only")
        updates[mode] = dict(
            history=h,
            elapsed=elapsed,
            valid_per_s=h["valid"] / elapsed,
            peak=g0.peak(dev),
            version=engine.state.version,
        )
        grad = flat([p.grad for p in ps]).cpu()
        theta = flat(ps).cpu()
        if mode == "reference":
            first = (grad, theta, engine.state.streams)
        else:
            diffs = dict(
                loss=abs(h["loss"] - updates["reference"]["history"]["loss"]),
                grad=delta(first[0], grad),
                theta=delta(first[1], theta),
                streams_equal=all(
                    torch.equal(a, b)
                    for a, b in zip(first[2], engine.state.streams, strict=True)
                ),
            )
        del engine, grad, theta
        gc.collect()
    return updates, diffs
