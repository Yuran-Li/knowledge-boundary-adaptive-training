"""Production policy B. The caller must join all ranks of a question first."""

from typing import NamedTuple
from math import sqrt

NAMES = ("M1", "M1-F", "GRPO-only")


class Plan(NamedTuple):
    action: str
    mask: tuple
    direction: str
    advantage: tuple


def phase1(y, arm):
    if arm not in NAMES:
        raise ValueError("unknown policy or arm")
    off = (False,) * 8
    none = (None,) * 8
    if len(y) != 8 or any(v not in ("0", "1", "U") for v in y):
        return Plan("FAULT", off, "", none)
    c, w, u = y.count("1"), y.count("0"), y.count("U")
    valid = tuple(v != "U" for v in y)
    if c == 8:
        return Plan("SKIP_ALL_CORRECT", off, "", none)
    if w == 8 and arm == "GRPO-only":
        return Plan("SKIP_ALL_WRONG", off, "", none)
    if w == 8:
        return Plan("OPSD", valid, "Reverse" if arm == "M1" else "Forward", none)
    if c and w:
        n = c + w
        mean = c / n
        std = sqrt(c * w / (n * (n - 1)))
        adv = tuple((int(v) - mean) / (std + 1e-6) if v != "U" else None for v in y)
        return Plan("GRPO_PARTIAL" if u else "GRPO_FULL", valid, "", adv)
    return Plan("SKIP_UNRESOLVED", off, "", none)


from ..common import check, digest, read, write, lines, sha

ARMS = tuple(prefix + a + "-1024" for prefix in ("", "Gemma-") for a in NAMES)


def decision(rewards, arm):
    check(
        arm in ARMS
        and len(rewards) == 8
        and all(str(v) in ("0", "1", "U", "F") for v in rewards),
        "invalid reward",
    )
    plan = phase1(
        tuple(map(str, rewards)), arm.removeprefix("Gemma-").removesuffix("-1024")
    )
    action = {
        "FAULT": "SKIP_SCORER_ERROR",
        "SKIP_ALL_WRONG": "SKIP_ZERO",
        "GRPO_FULL": "GRPO",
        "GRPO_PARTIAL": "GRPO",
    }.get(plan.action, plan.action)
    return plan._replace(action=action)


def route(rewards, arm):
    return decision(rewards, arm).action


def jobs(cfg, pairs, ys, grades):
    assert len(pairs) == 16 and len(ys) == len(grades) == 128
    arm = cfg["arm"]
    plans = [decision(grades[i : i + 8], arm) for i in range(0, 128, 8)]
    out = []
    for i, p in enumerate(plans):
        for j, keep in enumerate(p.mask):
            if not keep:
                continue
            adv = p.advantage[j]
            k = 8 * i + j
            x, h = pairs[i]
            if adv is not None:
                w = ("GRPO", adv)
                h = x
            else:
                assert (
                    cfg["guidance"] == "solution"
                    and plans[i].action == "OPSD"
                    and cfg["kl_direction"] == plans[i].direction.lower()
                )
                w = "forward" if cfg["kl_direction"] == "forward" else 1.0
            out.append((k, x, h, ys[k], w))
    return out


def divisors(batch):
    from collections import Counter

    ns = Counter(v[0] // 8 for v in batch)
    assert all(2 <= v <= 8 for v in ns.values())
    return {j: len(ns) * ns[j // 8] for j, *_ in batch}


def bind(cfg, step, version, fp, items, folder):
    from .core import archive, model_for

    rows = list(lines(archive() / model_for(cfg) / "train_slots.jsonl"))[
        128 * (step - 1) : 128 * step
    ]
    assert len(rows) == len(items) == 128 and len(set(k for k, x, s in items)) == 128
    for j, ((k, x, s), r) in enumerate(zip(items, rows, strict=True)):
        assert (r["seed"], r["slot"], r["step"], r["prompt_sha"]) == (
            s,
            j,
            step,
            digest(x),
        )
    path = folder.parent.parent / f"bound-{step:03}.json"
    payload = dict(
        step=step,
        version=version,
        adapter=fp,
        behavior=cfg["behavior"],
        roster=digest(rows),
        keys=[k for k, x, s in items],
    )
    if path.exists():
        assert read(path) == payload
    else:
        write(path, payload, True)
    for src in sorted(folder.parent.parent.parent.iterdir()):
        if (
            src == folder.parent.parent
            or not (src / f"commit-{step:03}.json").is_file()
        ):
            continue
        rec = read(src / f"commit-{step:03}.json")
        if rec["before"] != version:
            check(step != 1, "different initial LoRA")
            continue
        prior = read(src / f"bound-{step:03}.json")
        assert prior == payload and sha(src / f"step-{step:03}.json") == rec["row"]
        assert read(src / f"step-{step:03}.json")["keys"] == payload["keys"]
        for k, x, s in items:
            orig = src / "online" / folder.name / (k + ".json")
            if not orig.with_suffix(".claim").exists():
                continue
            assert read(orig.with_suffix(".claim")) == dict(
                seed=s, version=version, prompt=digest(x), step=step
            )
            y = read(orig)
            assert y["sha"] == digest(y["record"]) and y["record"]["adapter_sha"] == fp
            dst = folder / orig.name
            if dst.exists():
                assert read(dst) == y
            else:
                write(dst, y, True)
        if all((folder / (k + ".json")).exists() for k, _, _ in items):
            return
