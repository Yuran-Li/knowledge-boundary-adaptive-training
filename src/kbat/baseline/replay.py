"""Reward receipts only. Never decode, infer, or invoke a grader."""

from collections import Counter
import re, unicodedata
from ..common import check, digest, read, lines, js
from .core import (
    asset,
    cfg,
    table,
    private,
    recipe,
    tokenizer,
    prompt_pair,
    MODELS,
    METHODS,
    inventory,
    snapshot,
    plan,
)
from .loader import dataset
from .routing import decision, jobs, divisors
from .state import schedule, trajectory_key

ACTIONS = (
    "OPSD",
    "GRPO",
    "SKIP_ALL_CORRECT",
    "SKIP_ZERO",
    "SKIP_UNRESOLVED",
    "SKIP_SCORER_ERROR",
)


def check_data():
    lock = cfg("data.lock")
    for name in inventory():
        asset(name)
    c = cfg("common")
    rows, order, files = dataset(c)
    check(
        files == lock["training_files"]
        and digest(order) == lock["order"]
        and c["manifest_sha"] == lock["manifest"],
        "training manifest",
    )
    answers = list(lines(private() / "data/train" / c["dataset"] / "answers.jsonl"))
    from ..handoff import actual

    check(
        actual(private() / "data/train/mixed_zero_512/v1/train.jsonl")
        == lock["retained"],
        "retained split digest",
    )
    from .live import references

    references()
    from ..evaluation.score import distribution

    for dist in ("mv080", "mv090"):
        distribution(dist, private())
    old = {
        r["id"] for r in lines(private() / "data/train/mixed_zero_512/v1/train.jsonl")
    }
    members = table("build/membership.csv")
    check(
        Counter(r["layer"] for r in members)
        == {"mixed": 267, "zero": 400, "all_correct": 747},
        "candidate counts",
    )
    keep = [r for r in members if r["status"] == "selected"]
    ids = {r["id"]: r for r in keep}
    for field in ("cluster", "id", "C", "n", "problem_sha"):
        check(len({r[field] for r in keep}) == len(keep) == 1024, "unique " + field)
    check(
        len(old) == 512 and old == {r["id"] for r in keep if r["original"] == "1"},
        "512 retention",
    )
    check(
        sum(r["layer"] == "mixed" and r["k"] == "4" for r in keep) == 12, "early stops"
    )
    for r, a, e in zip(
        rows, answers, lines(asset("build/evidence.jsonl")), strict=True
    ):
        m = ids[r["id"]]
        check(
            set(a) == {"id", "verified_gold", "aliases"}
            and a["id"] == r["id"] == e["id"]
            and len(a["aliases"]) == int(m["alias_count"]),
            "answer identity",
        )
        check(
            digest(r["problem"].encode()) == m["problem_sha"] == e["raw"]
            and digest(r["verified_solution"].encode())
            == m["solution_sha"]
            == e["solution"]
            and digest(a) == m["gold_sha"] == e["target"],
            "content",
        )
        check(
            e["C"] == int(m["C"])
            and e["n"] == int(m["n"])
            and m["expert_sha"] == e["expert"],
            "upstream",
        )
    for step in order:
        check(
            Counter((ids[u]["layer"], ids[u]["original"]) for u in step["ids"])
            == {
                ("zero", "1"): 4,
                ("zero", "0"): 2,
                ("mixed", "1"): 4,
                ("all_correct", "0"): 6,
            },
            "stratum",
        )
    audit = read(asset("build/VALIDATION.json"))
    check(
        audit["protected_rows"] == 8270 and audit["manifest_sha"] == lock["manifest"],
        "protection",
    )
    qs = read(asset("level2/questions.json"))
    targets = read(asset("level2/targets.json"))
    roster = list(lines(asset("level2/roster.jsonl")))
    check(
        len(qs) == len(targets) == len(roster) == 3006
        and set(qs) == set(targets) == {r["id"] for r in roster}
        and "Omni/rule-00491" in qs,
        "external membership",
    )
    check(
        not set(qs) & ids.keys()
        and not {str(r["original"]) for r in roster} & ids.keys(),
        "ID overlap",
    )

    def norm(x):
        return digest(
            re.sub(r"\s+", "", unicodedata.normalize("NFKC", x)).casefold().encode()
        )

    check(
        not {norm(r["problem"]) for r in rows} & {norm(x) for x in qs.values()},
        "normalized overlap",
    )
    from .normalization import loose
    from ..evaluation.protocol import roster as original_roster
    import csv
    from .core import archive

    conflicts = archive().parent / "conflicts-v1.csv"
    check(
        not conflicts.is_symlink() and actual(conflicts) == lock["conflicts"],
        "conflict review",
    )
    with conflicts.open() as f:
        decisions = Counter(row["decision"] for row in csv.DictReader(f))
    check(
        decisions == dict(different=220, guard_propagation=29, duplicate=13),
        "duplicate decisions",
    )
    check(
        not {loose(r["problem"]) for r in rows} & {loose(x) for x in qs.values()},
        "canonical overlap",
    )
    for name in cfg("level1")["benchmarks"]:
        subset = (r for r in roster if r["bench"] == name)
        for raw, item in zip(original_roster(name, private()), subset, strict=True):
            u = item["id"]
            check(
                (
                    raw["id"],
                    raw["source_id"],
                    raw["problem"],
                    raw["target"],
                    raw["prompt"],
                    raw["seeds"][:8],
                )
                == (
                    u,
                    item["original"],
                    qs[u],
                    targets[u],
                    item["prompt"],
                    item["seeds"],
                ),
                "benchmark source binding",
            )
    rules = read(asset("level2/dedup_rules.json"))
    check(
        rules["train"] == len(rows)
        and all(rules["inputs"][k] == files[k] for k in ("order.json", "train.jsonl")),
        "protection population",
    )
    dedup = table("level2/decontamination.csv")
    check(
        not any(r["exclude"] for r in dedup)
        and sum(r["other_bench"] == "TRAIN" for r in dedup) == 3
        and sum(r["decision"] == "cross_flag" for r in dedup) == 11,
        "quarantine",
    )
    for m in MODELS:
        snapshot(m, True)
    return dict(
        train=len(ids),
        retained=len(old),
        external=len(qs),
        protected=audit["protected_rows"],
        similar_train=3,
        cross_flags=11,
        assets=len(inventory()),
        dataset=c["dataset"],
        manifest=lock["manifest"],
    )


def inputs(model):
    c = recipe(model, "m1")[0]
    rows, order, _ = dataset(c)
    tok = tokenizer(model)
    prompts = {}
    for row, e in zip(rows, lines(asset(model + "/evidence.jsonl")), strict=True):
        x, h = prompt_pair(tok, model, c, row)
        check(
            e["id"] == row["id"]
            and digest(x) == e["prompt_sha"]
            and digest(h) == e["teacher_sha"]
            and (len(x), len(h)) == (e["prompt"], e["teacher"]),
            "training template " + model,
        )
        prompts[row["id"]] = x
    slots = []
    for step, b in enumerate(order, 1):
        for j, u in enumerate(b["ids"]):
            i = (step - 1) * 16 + j
            for d in range(8):
                slots.append(
                    dict(
                        step=step,
                        slot=8 * j + d,
                        question=i,
                        draw=d,
                        rank=j % 4,
                        worker=d % 4,
                        id=u,
                        prompt_sha=digest(prompts[u]),
                        seed=100000 + 8 * i + d,
                    )
                )
    check(slots == list(lines(asset(model + "/train_slots.jsonl"))), "training slots")
    return prompts, order, slots


def receipt(r, arm):
    check(len(r["rewards"]) == 128, "missing slots")
    decisions = [decision(r["rewards"][k : k + 8], arm) for k in range(0, 128, 8)]
    masks = [list(p.mask) for p in decisions]
    chosen = [i for i in range(128) if masks[i // 8][i % 8]]
    check(
        [p.action for p in decisions] == r["actions"]
        and masks == r["masks"]
        and chosen == r["selected"]
        and [list(p.advantage) for p in decisions] == r["advantage"],
        "routing/advantages",
    )
    return decisions


def replay(model):
    prompts, order, slots = inputs(model)
    info = cfg(model)
    result = {}
    seen = {}
    evidence = {e["id"]: e for e in lines(asset(model + "/evidence.jsonl"))}
    ledgers, actions, summary = [
        table(model + "/" + f + ".csv")
        for f in ("train_slot_ledger", "routing", "train_steps")
    ]
    check(
        [len(ledgers), len(actions), len(summary)] == [24576, 3072, 192], "ledger sizes"
    )
    for method in METHODS:
        p = plan(model, method)
        c = p["config"]
        arm = c["arm"]
        history = read(asset(f"{model}/{method}/chain.json"))
        old = read(asset(f"{model}/{method}/plan.json"))
        ledger, route, steps = [
            [r for r in rows if r["arm"] == arm] for rows in [ledgers, actions, summary]
        ]
        counts = Counter()
        updates = 0
        empty = []
        version = c["initial"]
        fp = None
        fresh = 0
        for i, (batch, z, t) in enumerate(zip(order, history, steps, strict=True)):
            step = i + 1
            group = slots[128 * i : 128 * (i + 1)]
            s, com, r, d, req, bd = [
                z[k] for k in ("step", "commit", "receipt", "diag", "request", "bound")
            ]
            keys = [
                trajectory_key(None, c, step, version, j, prompts[a["id"]])
                for j, a in enumerate(group)
            ]
            check(
                bd
                == dict(
                    step=step,
                    version=version,
                    adapter=s["rollout_sha"],
                    behavior=c["behavior"],
                    roster=digest(group),
                    keys=keys,
                )
                and req
                == dict(
                    step=step,
                    version=version,
                    batch=batch,
                    keys=keys,
                    fp=s["rollout_sha"],
                ),
                "pre-update binding",
            )
            check(
                (fp is None or fp == s["rollout_sha"])
                and len(set(s["sync_ranks"])) == 4
                and s["keys"] == keys
                and s["before"] == com["before"] == version
                and s["batch"] == batch,
                "sync/step",
            )
            check(
                com["plan"] == digest(old)
                and com["row"]
                == digest(
                    (
                        js(
                            s
                            | dict(
                                divisors={int(k): v for k, v in s["divisors"].items()}
                            )
                        )
                        + "\n"
                    ).encode()
                )
                and com["scoring"] == digest((js(r) + "\n").encode()),
                "committed row",
            )
            check(
                r["rule"] == d["rule"] == info["reward"]
                and digest(req) == r["request"] == d["request"]
                and r["rewards"] == s["rewards"],
                "reward binding",
            )
            plans = receipt(r, arm)
            diag = receipt(d, arm)
            active = sum(any(a.mask) for a in plans)
            work = jobs(c, [(None, None)] * 16, [None] * 128, r["rewards"])
            check(
                [j[0] for j in work] == s["trained_slots"] == r["selected"]
                and s["denom"] == len(work)
                and s["divisors"] == {str(k): v for k, v in divisors(work).items()},
                "loss reduction",
            )
            used = []
            for rank, shard in enumerate(s["shards"]):
                check(shard["version"] == version, "shard version")
                for v in shard["members"]:
                    j = v["j"]
                    u = group[j]["id"]
                    item = evidence[u]
                    is_pg = plans[j // 8].action == "GRPO"
                    check(
                        j // 8 % 4 == rank
                        and v["divisor"] == s["divisors"][str(j)]
                        and v["prompt"] == item["prompt_sha"]
                        and v["context"]
                        == item["prompt_sha" if is_pg else "teacher_sha"],
                        "context or reduction",
                    )
                    check(
                        v["length"] == int(ledger[i * 128 + j]["tokens8"])
                        and str(v["eos"]) == ledger[i * 128 + j]["eos8"],
                        "effective tokens",
                    )
                    if is_pg:
                        check(
                            v["branch"] == "GRPO"
                            and v["old"] == "pre_update_actor_detach"
                            and v["advantage"] == plans[j // 8].advantage[j % 8],
                            "old policy",
                        )
                    else:
                        check(v["direction"] == c["kl_direction"], "teacher direction")
                    used.append(j)
            check(
                len(s["shards"]) == 4 and sorted(used) == r["selected"],
                "rank accounting",
            )
            check(
                s["active"] == active
                and s["question_weight"] == (1 / active if active else 0)
                and s["lr"] == schedule(c, updates)["lr"],
                "active scale/LR",
            )
            if not active:
                empty.append(step)
                check(
                    s["post_version"] == version and s["delta_l2"] == 0, "empty update"
                )
            updates += int(bool(active))
            check(
                s["updated"] == com["updated"] == bool(active)
                and s["updates"] == com["updates"] == updates == int(t["updates"])
                and s["next_lr"] == schedule(c, updates)["lr"]
                and s["step"] == com["step"] == int(t["step"]) == step,
                "optimizer cursor",
            )
            check(
                s["post_version"] == com["version"] and s["actions"] == r["actions"],
                "commit",
            )
            version, fp = com["version"], s["sync_sha"]
            check(
                all(int(t[k]) == r["actions"].count(k) for k in ACTIONS), "step counts"
            )
            counts.update(r["actions"])
            for j, u in enumerate(batch["ids"]):
                a = route[i * 16 + j]
                check(
                    (a["id"], int(a["step"]), int(a["position"])) == (u, step, j),
                    "question alignment",
                )
                for n, choice in [(4, diag[j]), (8, plans[j])]:
                    check(
                        a[f"action{n}"] == choice.action
                        and a[f"mask{n}"] == "".join(str(int(x)) for x in choice.mask),
                        "mask ledger",
                    )
            for j, slot in enumerate(group):
                a = ledger[i * 128 + j]
                key = keys[j]
                check(
                    (
                        int(a["step"]),
                        int(a["position"]),
                        int(a["draw"]),
                        a["id"],
                        int(a["seed"]),
                        a["key"],
                    )
                    == (step, j // 8, j % 8, slot["id"], slot["seed"], key),
                    "slot alignment",
                )
                check(
                    a["output"] == z["outputs"][j]
                    and a["score8"] == z["scores"][j]
                    and a["reward8"] == str(r["rewards"][j])
                    and a["reward4"] == str(d["rewards"][j])
                    and a["active"] == str(j in r["selected"]),
                    "slot receipt",
                )
                new = key not in seen
                check(
                    str(new) == a["physical"]
                    and (new or step == 1 and seen[key] == a["output"]),
                    "physical reuse",
                )
                seen[key] = a["output"]
                fresh += new
        result[method] = dict(
            actions={k: counts[k] for k in ACTIONS},
            updates=updates,
            empty=empty,
            physical=fresh,
            logical=len(ledger),
            config=p["config_sha"],
        )
    return dict(
        arms=result,
        physical=len(seen),
        logical=len(ledgers),
        reused=len(ledgers) - len(seen),
    )
