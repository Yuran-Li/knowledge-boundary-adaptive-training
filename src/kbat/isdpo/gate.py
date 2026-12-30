"""Numerical admission before optimizer.step. Transport and journalling live outside this layer."""

import math
import numpy as np
from research.isdpo.kernel import TOL
from ..common import check, digest
from .reduction import measure, clip

COLUMNS = (
    "F R D check H u lp_train lp_roll log_rho rawIS IS mass_q mass_p weighted".split()
)


def stats(v):
    return dict(
        n=len(v),
        sum=float(v.sum(dtype=np.float64)),
        mean=float(v.mean(dtype=np.float64)),
        min=float(v.min()),
        max=float(v.max()),
        **dict(
            zip(
                ["p05", "p50", "p90", "p95", "p99"],
                map(float, np.percentile(v, [5, 50, 90, 95, 99])),
            )
        ),
    )


def summary(trace, mean):
    if trace is None:
        return {}, []
    check(trace.shape[1] in (14, 19) and np.isfinite(trace).all(), "nonfinite trace")
    arr = dict(zip(COLUMNS, trace.T))
    arr["wH"] = arr["u"] / mean
    arr["final"] = arr["weighted"] / mean
    check(
        abs(arr["wH"].mean(dtype=np.float64) - 1) < TOL["entropy"]
        and arr["IS"].max() <= 2,
        "entropy / IS",
    )
    info = {k: stats(v) for k, v in arr.items()}
    info.update(
        count=len(trace),
        is_over=int((arr["rawIS"] > 2).sum()),
        missing=0,
        max_deviation=float(abs(arr["D"] - arr["check"]).max()),
        u_bar=mean,
    )
    top = []
    if trace.shape[1] == 19:
        for i, k in enumerate(("mass_q", "mass_p", "F", "R", "D")):
            v = arr[k].astype(float)
            z = trace[:, 14 + i].astype(float)
            unit = 100 if i < 2 else 1
            top.append(
                dict(
                    metric=k,
                    positions=len(trace),
                    unit="%" if i < 2 else "nat",
                    sum100=z.sum(),
                    sum128=v.sum(),
                    sum_abs_delta=abs(v - z).sum(),
                    mean100=z.mean() * unit,
                    mean128=v.mean() * unit,
                    delta=(v - z).mean() * unit,
                    abs_delta=abs(v - z).mean() * unit,
                )
            )
    return info, top


def alerts(history, g):
    joint = [v for v in history if v["D"] and v["R"]] + [g] if g["D"] and g["R"] else []
    recent = joint[-8:]
    scales = [v["scale"] for v in recent]
    clips = sum(v["clipped"] for v in recent)
    warnings = []
    if joint:
        if (g["ratio"] or 0) > 3:
            warnings.append("D/R>3")
        if g["projR"] is not None and g["projR"] < 0:
            warnings.append("negative GRPO projection")
        for k, test, label in [
            ("ratio", lambda x: x > 5, "D/R>5 x3"),
            ("projR", lambda x: x < 0.1, "GRPO projection<10% x3"),
            ("cos", lambda x: x < 0, "negative cosine x3"),
        ]:
            if len(joint) >= 3 and all(
                v[k] is not None and test(v[k]) for v in joint[-3:]
            ):
                warnings.append(label)
        if len(joint) == 4 and clips == 4 or len(joint) >= 8 and clips >= 7:
            warnings.append("frequent clipping")
        if g["near"]:
            warnings.append("near cancellation")
    return dict(
        joint=len(joint) or None,
        window=len(scales),
        clips=clips,
        median_scale=float(np.median(scales)) if scales else None,
        min_scale=min(scales) if scales else None,
        warnings=warnings,
        status="PASS_WITH_WARNING" if warnings else "PASS",
    )


def advantages(plans, tags):
    out = []
    for i, p in enumerate(plans):
        if p.action != "GRPO":
            continue
        a = np.array([v for v in p.advantage if v is not None])
        check(abs(a.sum()) < 1e-10, "advantage sum")
        out.append(
            dict(
                group=i,
                c=tags[i * 8 : i * 8 + 8].count("1"),
                m=len(a),
                pos=float(a.max()),
                neg=float(a.min()),
                abs_mean=float(abs(a).mean()),
                rms=float(np.sqrt((a * a).mean())),
                residual=float(a.sum()),
            )
        )
    return out


def admit(
    recipe,
    route,
    tags,
    sources,
    rows,
    reduced,
    params,
    opt,
    history,
    updates,
    version,
    ema_stamp,
    width,
    *,
    schedule_cfg=None,
):
    step = len(history) + 1
    branches, trace, mean = reduced
    actions = [p.action for p in route.plans]
    D, R = actions.count("SDPO"), actions.count("GRPO")
    N = D + R
    adv = advantages(route.plans, tags)
    check(
        N == len({j // 8 for j, *_ in route.jobs}) and R == len(adv), "active questions"
    )
    check([v["j"] for v in rows] == list(route.denominators), "slot order")
    for rec, (j, x, h, y, w) in zip(rows, route.jobs, strict=True):
        plan = route.plans[j // 8]
        check(
            rec["divisor"] == route.denominators[j] == N * sum(plan.mask)
            and plan.mask[j % 8],
            "divisor",
        )
        check(
            rec["length"] == len(y)
            and rec["branch"] == plan.action
            and rec["ema"] == ema_stamp,
            "answer identity",
        )
        check(
            (rec["prompt"], rec["context"], rec["tokens"])
            == (digest(x), digest(h), digest(y)),
            "rank inputs",
        )
        if w == "SDPO":
            check(j in sources and tags[j] == "0" and x != h, "teacher inputs")
        else:
            check(rec["advantage"] == plan.advantage[j % 8], "advantage")
    sd = [v for v in rows if v["branch"] == "SDPO"]
    rl = [v for v in rows if v["branch"] == "GRPO"]
    n = sum(v["length"] for v in sd)
    check(
        len(sd) == D * 8 == len(sources)
        and n == (len(trace) if trace is not None else 0),
        "SDPO coverage",
    )
    dist, top = summary(trace, mean)
    check(
        bool(top) == (D > 0 and not any(q["D"] for q in history)),
        "first SDPO diagnostic",
    )
    if n:
        check(
            np.isclose(
                sum(v["loss"] * v["length"] for v in sd),
                dist["final"]["sum"],
                atol=2e-5,
                rtol=3e-5,
            ),
            "weighted loss",
        )
    g = dict(
        mixed=recipe.mixed,
        step=step,
        updates=updates + int(bool(N)),
        before=version,
        ema_before=ema_stamp,
        D=D,
        R=R,
        N=N,
        D_answers=len(sd),
        R_answers=len(rl),
        D_tokens=n,
        R_tokens=sum(v["length"] for v in rl),
        denominators=route.denominators,
        lr=opt.param_groups[0]["lr"],
        adv=adv,
        dist=dist,
        top=top,
        prefilled=sum(v == "vllm_v1_prefill" for v in sources.values()),
        rl_clips=sum(v["ratio_clipped"] for v in rl),
        K=128,
        cap=None,
        entropy_beta=1.0,
        sdpo_lambda=1.0,
        rank_count=width,
        order=[v["j"] for v in rows],
    )
    for k, group in [("D", sd), ("R", rl)]:
        value = sum(v["loss"] / v["divisor"] for v in group)
        g[k + "_weight"] = g[k] / N if N else None
        g[k + "_loss"] = value if group else None
        g[k + "_question_mean"] = value * N / g[k] if group else None
        g[k + "_answer_mean"] = (
            sum(v["loss"] for v in group) / len(group) if group else None
        )
    if N:
        g.update(measure(branches, params, opt))
        check((D or g["a"] == 0) and (R or g["b"] == 0), "absent branch")
        g.update(
            D_norm=g["a"] * N / D if D else None, R_norm=g["b"] * N / R if R else None
        )
        from ..unified.epochs import schedule, BATCHES

        expected = schedule(schedule_cfg or dict(steps=BATCHES, lr=5e-6), updates)
        check(
            math.isclose(g["lr"], expected["lr"], rel_tol=1e-12),
            "scheduler",
        )
        clip(params, g)
        check(
            all(math.isfinite(v["loss"]) for v in rows)
            and g["rl_clips"] == 0
            and len(set(g["order"])) == len(rows),
            "loss/ratio",
        )
    g.update(alerts(history, g))
    g["checks"] = (
        [
            "graph",
            "support",
            "response_mask",
            "KL",
            "entropy",
            "IS",
            "advantage",
            "rank_sum",
            "vector",
            "clip",
        ]
        if N
        else ["empty"]
    )
    return g
