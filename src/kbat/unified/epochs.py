"""Derive candidate passes from the immutable, single-pass KBAT-1024 release."""

from collections import Counter, defaultdict
import random

from ..baseline import core, loader
from ..common import check, digest

BATCHES = 1024 // 16
SLOTS = 16 * 8


def batches(epochs):
    check(type(epochs) is int and epochs > 0, "positive integer epochs required")
    return epochs * BATCHES


def total(ident):
    return batches(ident.get("runtime", {}).get("epochs", 1))


def schedule(cfg, updates):
    steps = cfg["steps"]
    check(
        steps == batches(cfg.get("epochs", 1)) and 0 <= updates <= steps,
        "schedule cursor",
    )
    if "online_f2" in cfg:
        steps = cfg["online_f2"]["decay_steps"]
    lr = cfg["lr"] if updates == 0 else cfg["lr"] * (steps - updates) / steps
    return dict(step=updates, kind="linear", lr=lr)


def order_for(first, epochs, seed):
    """Shuffle within each source/stratum; preserve each original slot's quota."""
    batches(epochs)
    if epochs == 1:
        return first
    strata = {
        r["id"]: (r["layer"], r["original"])
        for r in core.table("build/membership.csv")
        if r["status"] == "selected"
    }
    quota = {
        ("zero", "1"): 4,
        ("zero", "0"): 2,
        ("mixed", "1"): 4,
        ("all_correct", "0"): 6,
    }
    pools = defaultdict(list)
    for b in first:
        check(Counter(strata[u] for u in b["ids"]) == quota, "frozen batch strata")
        for u, i in zip(b["ids"], b["index"], strict=True):
            pools[strata[u]].append((u, i))
    out = list(first)
    for epoch in range(2, epochs + 1):
        rng = random.Random(seed + epoch - 1)
        shuffled = {}
        for key in sorted(pools):
            values = pools[key].copy()
            rng.shuffle(values)
            shuffled[key] = iter(values)
        for b in first:
            pairs = [next(shuffled[strata[u]]) for u in b["ids"]]
            out.append(
                dict(
                    epoch=epoch,
                    step=len(out) + 1,
                    ids=[u for u, _ in pairs],
                    index=[i for _, i in pairs],
                )
            )
    return out


def roster_for(order, frozen, seed):
    check(len(frozen) == BATCHES * SLOTS, "frozen roster")
    if len(order) == BATCHES:
        return frozen
    prompts = {x["id"]: x["prompt_sha"] for x in frozen}
    check(len(prompts) == 1024, "prompt coverage")
    out = list(frozen)
    for b in order[BATCHES:]:
        for j in range(SLOTS):
            uid = b["ids"][j // 8]
            out.append(
                dict(
                    id=uid,
                    prompt_sha=prompts[uid],
                    step=b["step"],
                    slot=j,
                    seed=seed + len(out),
                    draw=j % 8,
                    question=len(out) // 8,
                    rank=j // 8 % 4,
                    worker=j % 4,
                )
            )
    return out


def extend(plan, epochs):
    """The immutable one-pass recipe remains the parent of every longer run."""
    steps = batches(epochs)
    if epochs == 1:
        return plan
    cfg = plan["recipe"]
    check(cfg["steps"] == BATCHES and cfg["epochs"] == 1, "single-pass parent")
    _, first, _ = loader.dataset(cfg)
    check(digest(first) == plan["order"], "frozen parent order")
    order = digest(order_for(first, epochs, cfg["seed"]))
    cfg = dict(cfg, epochs=epochs, steps=steps)
    budget = dict(
        plan["budget"],
        epochs=epochs,
        batches=steps,
        max_updates=steps,
        prompts=steps * cfg["batch"],
        slots=steps * SLOTS,
        shared_first=SLOTS,
        batches_per_epoch=BATCHES,
        unique_prompts=1024,
    )
    return dict(
        plan,
        recipe=cfg,
        order=order,
        budget=budget,
        scientific_id=digest(
            [
                plan["model"],
                plan["method"],
                cfg,
                plan["guard"],
                plan["components"]["mixed"],
                order,
            ]
        ),
    )


def reward_cache(root, step):
    epoch = (step - 1) // BATCHES + 1
    cache = root / "reward_cache"
    return cache if epoch == 1 else cache / f"epoch-{epoch:03}"


def model_dir(step):
    return f"online/step-{step+1:03}"
