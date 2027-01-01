"""Read-only reconstruction from the four original releases. No model loading."""

import collections
import csv
import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from research.scientific_config import resolve

from ..baseline import core, loader
from ..common import digest, lines, read, sha, write
from ..science.batch import Routing
from ..unified.epochs import order_for
from .branch import Branch, Config
from .judge import Judge, Store
from .knowledge import Prompts, load_bank


def table(path, rows):
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def native(root, out, bank, seen, tok):
    p = root / "g0"
    v = p / "vault" / root.name / "vast68774842/g0"
    head = read(v / "VERIFIED")
    assert (
        head["batch"] == 128
        and head["point"] == read(p / "logs/training-archive.json")["point"]
    )
    idx = read(v / "indexes" / head["point"])
    files = idx["files"]
    assert idx["seal"] == digest([idx["manifest"], files])
    assert (
        head["point"]
        == idx["point"]
        == digest([idx["scope"], idx["seal"], idx["sizes"], idx["phase"]])
    )

    def obj(key):
        f = v / "objects" / files[key]
        assert sha(f) == files[key]
        return read(f)

    recipe, plan = resolve("grpo", platform="vast", epochs=2)
    parent = read(p / "plan.json")
    order = order_for(loader.dataset(plan["recipe"])[1], 2, plan["recipe"]["seed"])
    assert digest(order) == parent["order"] == plan["order"]
    r2, alternate = resolve("m1-f", epochs=2, platform="vast")
    config = alternate["recipe"]
    paired = {
        row["id"]: core.prompt_pair(tok, core.Q, config, row)
        for row in loader.dataset(config)[0]
    }
    prompts = Prompts(tok, config["wrapper"])
    controls = [
        Branch(
            Config("full_solution", 2, config["lr"], 128, normalization=norm),
            {},
            prompts,
        )
        for norm in ("native_joint", "separate")
    ]
    static = Branch(Config("shared_static", 2, config["lr"], 128), bank, prompts)
    covered_steps = covered_events = 0
    prev = {}
    stats = []
    batches = []
    trans = collections.Counter()
    slots = set()
    for n, b in enumerate(order, 1):
        grade, score, diag, auto = [
            obj(f"{k}-{n:03d}.json") for k in ["graded", "score", "diagnostics", "auto"]
        ]
        assert (
            score["batch"] == b
            and grade["auto"] == files[f"auto-{n:03d}.json"]
            and grade["request"] == digest(score)
        )
        ids = b["ids"]
        tags = grade["rewards"]
        pairs = [paired[q] for q in ids]
        ys = []
        keys = score["keys"]
        for j, (k, z) in enumerate(zip(keys, auto["slots"], strict=True)):
            item = obj(f"online/step-{n:03d}/{k}.json")
            r = item["record"]
            y = r["token_ids"]
            assert r["prompt_sha"] == digest(pairs[j // 8][0])
            assert (
                k == r["key"] == z["key"]
                and k not in slots
                and r["seed"] == 100000 + 128 * (n - 1) + j
            )
            assert (
                r["adapter_sha"] == score["fp"]
                and z["output"] == digest(r) == item["sha"]
                and z["ids_sha"] == digest(y)
            )
            assert (
                z["id"] == ids[j // 8]
                and z["draw"] == j % 8
                and z["tokens"] == len(y)
                and tags[j] == z["reward"]
            )
            slots.add(k)
            ys.append(y)
        route = Routing.bind(recipe, pairs, ys, tags)
        route.verify(grade)
        assert {r["j"]: r["length"] for r in diag["rows"]} == {
            j: len(ys[j]) for j in route.denominators
        }
        alt = Routing.bind(r2, pairs, ys, tags)
        c = collections.Counter(x.action for x in route.plans)
        m, z = c["GRPO"], c["SKIP_ZERO"]
        for j in route.denominators:
            assert alt.denominators[j] * m == route.denominators[j] * (m + z)
        for branch in controls:
            mapped, log = branch.transform(b, alt, keys, ys, config)
            assert [
                job for job in mapped.jobs if isinstance(job[-1], tuple)
            ] == route.jobs
            assert sum(len(a["slots"]) for a in log["questions"]) == 8 * z
            if branch.config.normalization == "separate":
                assert all(
                    mapped.denominators[j] == div
                    for j, div in route.denominators.items()
                )
            else:
                assert mapped.denominators == alt.denominators
        if z and all(a.action != "OPSD" or q in bank for q, a in zip(ids, alt.plans)):
            mapped, log = static.transform(b, alt, keys, ys, config)
            assert sum(len(a["slots"]) for a in log["questions"]) == 8 * z
            covered_steps += 1
            covered_events += z
        batches.append(
            dict(
                step=n,
                epoch=b["epoch"],
                mixed=m,
                zero=z,
                ratio=m / (m + z) if m + z else 0,
                old_jobs=len(route.jobs),
                joint_jobs=len(alt.jobs),
            )
        )
        for i, q in enumerate(ids):
            action = route.plans[i].action
            state = {
                "SKIP_ZERO": "Z",
                "GRPO": "M",
                "SKIP_ALL_CORRECT": "A",
                "SKIP_UNRESOLVED": "U",
                "SKIP_SCORER_ERROR": "F",
            }[action]
            assert (q in prev) == (b["epoch"] == 2)
            before = prev.get(q, "")
            prev[q] = state
            if before:
                trans[before + "-" + state] += 1
            y = ys[i * 8 : i * 8 + 8]
            stats.append(
                dict(
                    step=n,
                    epoch=b["epoch"],
                    qid=q,
                    state=state,
                    prior=before,
                    dag=int(q in bank),
                    tokens=sum(map(len, y)),
                    same_tokens=sum((q, digest(v)) in seen for v in y),
                    identical_request=sum(
                        (q, k, digest(v)) in seen
                        for k, v in zip(keys[i * 8 : i * 8 + 8], y)
                    ),
                )
            )
    table(out / "routes.csv", stats)
    table(out / "batches.csv", batches)
    assert len(slots) == 16384 and len(prev) == 1024
    zero = [x for x in stats if x["state"] == "Z"]
    unique = set(r["qid"] for r in zero)
    return dict(
        static_batches=covered_steps,
        static_zero_events=covered_events,
        point=head["point"],
        epochs=[
            dict(collections.Counter(x["state"] for x in stats if x["epoch"] == e))
            for e in (1, 2)
        ],
        transitions=dict(trans),
        zero_unique=len(unique),
        without_dag=len(unique - bank.keys()),
        missing_events=sum(1 - x["dag"] for x in zero),
        zero_tokens=sum(x["tokens"] for x in zero),
        same_tokens=sum(x["same_tokens"] for x in zero),
        identical=sum(x["identical_request"] for x in zero),
        joint_batches=sum(x["mixed"] * x["zero"] > 0 for x in batches),
        ratio_mean=np.mean([x["ratio"] for x in batches if x["mixed"]]),
        zero_max=max(x["zero"] for x in batches),
        zero_steps=sum(x["zero"] > 0 for x in batches),
    )


def parse(raw, n):
    # Independent implementation of the frozen node-label portion of the grammar.
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError()
        return dict(items)

    try:
        values = json.loads(raw, object_pairs_hook=unique)["k"]
    except (ValueError, KeyError, TypeError):
        values = []
    pred = ["X"] * n
    if not isinstance(values, list):
        return pred
    keys = [
        v[0] if isinstance(v, list) and v and type(v[0]) is int else -1 for v in values
    ]
    for i, v in zip(keys, values):
        if 1 <= i <= n and keys.count(i) == 1 and len(v) == 5:
            _, lab, b, q, r = v
            if (
                lab in ("P", "N", "U") and type(b) is int and [b, q, r] == [0, "", "-"]
            ) or (lab == "Y" and r in ("H", "R", "U")):
                pred[i - 1] = lab
    return pred


def replay(u, t, j, old, grpo, out):
    tic = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    man = read(u / "source_manifest.json")
    db = Path(man["data"])
    train = list(lines(db / "train.jsonl"))
    rows = {r["id"]: r for r in train}
    assert len(train) == len(rows) == 1024 and all(
        r["verified_solution"].strip() for r in train
    )
    roster = list(csv.DictReader((u / "roster.csv").open()))
    lock = read(u / "dag_lock.json")["graphs"]
    labels = read(u / "labels_lock.json")["final"]
    index = {}
    for r in roster:
        q = r["qid"]
        src = train[int(r["train_index"])]
        assert (
            src["id"] == q
            and digest(src["problem"].encode()) == r["problem_sha"]
            and digest(src["verified_solution"].encode()) == r["solution_sha"]
        )
        index[q] = dict(
            file=r["code"] + ".json",
            sha=lock[r["code"]],
            source=digest([src["problem"], src["verified_solution"]]),
        )
    write(out / "bank.json", dict(schema="rq2-dag/1", graphs=index))
    bank = load_bank(train, out / "bank.json", complete=False, graph_root=u / "graphs")
    assert bank.keys() <= rows.keys() and len(bank) == len(roster) == 184
    table(
        out / "coverage.csv",
        [
            dict(
                qid=q,
                dag=int(q in bank),
                source=digest([r["problem"], r["verified_solution"]]),
            )
            for q, r in rows.items()
        ],
    )
    data = t / "inputs/data"
    plan = read(data / "plan.json")
    cfg = plan["config"]
    assert cfg["loss_k"] == 128 and cfg["clip_norm"] == 0.1
    freeze = read(j / "prediction_seal.json")
    assert sha(j / "protocol.json") == freeze["protocol"]
    link = read(j / "private/link.json")
    inverse = {r["key"]: rid for rid, r in link.items()}
    parsed = {r["rid"]: r["parsed"]["k"] for r in lines(j / "results/parsed.jsonl")}
    predictions = {}
    for f, h in freeze["steps"].items():
        path = j / "receipts" / f
        assert sha(path) == h
        for r in read(path)["results"]:
            rid = r["rid"]
            assert rid not in predictions and digest(r["text"].encode()) == r["hash"]
            predictions[rid] = parse(r["text"], len(link[rid]["keys"]))
            assert predictions[rid] == [v["label"] for v in parsed[rid]]
    assert len(predictions) == len(link) == 1472
    tok = Tokenizer.from_file(man["tokenizer"])
    tok.no_padding()
    tok.no_truncation()
    prompts = Prompts(tok, cfg["wrapper"])
    states = {s["key"]: s for s in lines(u / "final/states.jsonl")}
    details = {
        r["qid"]: {k["key"]: k for k in r["detail"]}
        for r in read(old / "accepted/disclosure.json")
    }
    consumption = {
        x["key"]: x for x in read(data / "consumption.json") if x["arm"] == "F2"
    }
    assert len(consumption) == 1472
    batches = {}
    for i, b in enumerate(plan["batches"], 1):
        d = t / f"vault/TRAIN/zero_offline_v2/real/F2/step-{i:03d}"
        c = read(d / "commit.json")
        r = read(d / "research.json")
        assert c["cursor"] == i == r["step"] and c["transaction"] == r[
            "transaction"
        ] == digest(c["evidence"])
        assert c["evidence"]["batch"] == digest(b) and c["evidence"]["arm"] == "F2"
        assert r["version"] == c["version"]
        for q in b:
            batches[q] = i
    assert len(batches) == 184
    records = []
    nodes = []
    seen = set()
    types = collections.Counter()
    calls = 0
    expected = {}

    def history(uid, question, criteria, tokens):
        nonlocal calls
        calls += 1
        req = expected[uid]
        assert (
            req["answer"] == digest(tokens)
            and req["question"] == question
            and req["nodes"] == [n["id"] for n in criteria]
        )
        return dict(request=uid, labels=req["labels"])

    store = Store(
        out / "judge_cache",
        Judge(
            "RQ2-main-session",
            sha(u / "labels_lock.json"),
            sha(u / "protocol.md"),
            history,
        ),
    )

    def branch(mode):
        return Branch(
            Config(mode, 1, 5e-6, 64),
            bank,
            prompts,
            store if mode in ("adaptive_f2", "shared_matched") else None,
        )

    branches = {
        m: branch(m)
        for m in ("adaptive_f2", "shared_matched", "shared_static", "full_dag")
    }
    for qrow in lines(u / "panel.jsonl"):
        q = qrow["qid"]
        g = bank[q]
        f = data / "inputs" / q
        assert sha(f) == plan["files"][q]
        src = read(f)
        x = prompts.encode(g.question)
        assert (
            x == src["x"]
            and g.question == qrow["question"]
            and g.solution_sha == digest(qrow["solution"].encode())
        )
        assert src["h"] == prompts.encode(
            g.question + cfg["wrapper"] + qrow["solution"]
        )
        assert list(g.nodes) == qrow["dag"]["nodes"]
        ys = []
        keys = []
        preds = []
        step = qrow["step"]
        for i, (a, y) in enumerate(zip(qrow["attempts"], src["rows"], strict=True)):
            k = a["key"]
            rid = inverse[k]
            ref = link[rid]
            raw = read(ref["source"])
            ids = y["y"]
            assert (
                a["slot"] == i == ref["slot"] == y["slot"]
                and k == y["key"] == raw["record"]["key"]
                and ref["qid"] == q
            )
            assert (
                digest(raw["record"]) == raw["sha"]
                and raw["record"]["token_ids"] == ids
                and tok.decode(ids) == a["text"]
            )
            assert (
                digest(ids) == y["tokens_sha"]
                and y["mask"] == [1] * len(ids)
                and digest(bytes(y["mask"])) == y["mask_sha"]
            )
            path = next(p for p in labels if Path(p).stem == a["blind"])
            assert (
                sha(u / path) == labels[path] and read(u / path)["marks"] == a["marks"]
            )
            lab = {n: v["label"] for n, v in a["marks"].items()}
            pred = dict(zip(ref["keys"], predictions[rid], strict=True))
            assert pred.keys() == lab.keys() == g.parents.keys()
            binding = dict(
                graph=g.signature,
                qid=q,
                answer=digest(ids),
                judge=store.judge.identity(),
                epoch=1,
                step=step,
                slot=i,
                key=k,
            )
            expected[digest(binding)] = dict(
                answer=digest(ids),
                question=g.question,
                nodes=list(g.parents),
                labels=lab,
            )
            seen.update([(q, digest(ids)), (q, k, digest(ids))])
            ys.append(ids)
            keys.append(k)
            preds.append(pred)
        chosen = {name: b.select(g, ys, keys, 1, step) for name, b in branches.items()}
        variants = set()
        for i, k in enumerate(keys):
            y = src["rows"][i]
            n = len(ys[i])
            dt = details[q][k]
            cons = consumption[k]
            h, info = chosen["adaptive_f2"][i]
            s = states[k]
            p = set(info["visible"])
            r = set(info["reached"])
            fr = set(info["frontier"])
            assert (
                r == set(s["R"]) == set(dt["R"])
                and fr == set(s["frontier"]) == set(dt["frontier"])
                and p == set(s["PI_nodes"]) == set(dt["P"])
            )
            assert (
                digest(h) == dt["F2"] == y["pi"] == cons["u"]
                and h == src["pi"][y["pi"]]
                and tok.decode(h, skip_special_tokens=False)
                == tok.decode(src["pi"][y["pi"]], skip_special_tokens=False)
            )
            assert chosen["full_dag"][i][0] == src["pi"][src["all"]]
            assert (
                cons["step"],
                cons["slot"],
                cons["N"],
                cons["denom"],
                cons["mask"],
                cons["y"],
                cons["x"],
            ) == (batches[q], i, n, 16 * n, y["mask_sha"], digest(ys[i]), digest(x))
            ix = np.arange(n)
            assert cons["align"] == digest(
                np.stack([ix, ix + len(x) - 1, ix + len(h) - 1, ys[i]], 1)
                .astype("<i4")
                .tobytes()
            )
            variants.add(tuple(sorted(p)))
            pred = preds[i]

            def close(flag):
                return g.reveal(
                    {
                        a: "YES" if v == "Y" or (flag and v in ("X", "U")) else "NO"
                        for a, v in pred.items()
                    }
                )

            lo, lf = close(False)
            hi, hf = close(True)
            for node in g.nodes:
                z = node["id"]
                nodes.append(
                    dict(
                        qid=q,
                        slot=i,
                        node=z,
                        size=len(g.order),
                        depth=g.depth[z],
                        relation=relation(node["claim"]),
                        gold=info["labels"][z],
                        pred=pred[z],
                        gold_closed=int(z in r),
                        pred_closed=int(z in lo),
                    )
                )
            item = dict(
                qid=q,
                key=k,
                slot=i,
                N=n,
                size=len(g.order),
                student=len(x),
                expert=len(src["h"]),
                invalid=int(bool(set(pred.values()) & {"U", "X"})),
            )
            for key, value in [
                ("r", r),
                ("f", fr),
                ("p", p),
                ("qr", lo),
                ("qf", lf),
                ("qp", lo | lf),
                ("upper", hi | hf),
            ]:
                item[key] = json.dumps(sorted(value))
            for method, (prompt, record) in [(a, b[i]) for a, b in chosen.items()]:
                assert (prompt == h) == (set(record["visible"]) == p)
                item[method] = json.dumps(record["visible"])
                item[method + "_input"] = len(prompt)
                item[method + "_knowledge"] = record["knowledge_tokens"]
            qh, kn = prompts.get(g, lo | lf)
            item.update(
                qwen_input=len(qh),
                qwen_knowledge=kn,
                prompt_exact=int(h == qh),
                necessary=int(not (lo | lf <= p <= hi | hf)),
                possible=int(lo | lf != p or hi | hf != p),
            )
            records.append(item)
        types[
            "varied"
            if len(variants) > 1
            else "same"
            if len(next(iter(variants))) == len(g.order)
            else "subset"
        ] += 1
    assert len(expected) == len(records) == 1472 and len(nodes) == 6384
    table(out / "disclosures.csv", records)
    table(out / "judgments.csv", nodes)
    actual = [
        len(bank),
        len(records),
        sum(len(g.order) for g in bank.values()),
        len(nodes),
        sum(v["N"] for v in records),
        len({v["qid"] for v in records if v["p"] != v["full_dag"]}),
        sum(v["p"] != v["full_dag"] for v in records),
        sum(v["N"] for v in records if v["p"] != v["full_dag"]),
    ]
    assert actual == [184, 1472, 798, 6384, 7171001, 155, 1091, 5721782] and types == {
        "varied": 65,
        "same": 29,
        "subset": 90,
    }
    sec = time.monotonic() - tic
    print("F2 PASS", actual, types, "callbacks", calls, flush=True)
    online = native(grpo, out, bank, seen, tok)
    result = dict(
        historical=actual,
        groups=dict(types),
        online=online,
        seconds=sec,
        all_seconds=time.monotonic() - tic,
        judge_calls=calls,
        inputs={
            str(f): sha(f)
            for f in [
                db / "train.jsonl",
                u / "dag_lock.json",
                u / "labels_lock.json",
                u / "panel.jsonl",
                data / "plan.json",
                data / "consumption.json",
                j / "prediction_seal.json",
                grpo / "g0/plan.json",
                Path(man["tokenizer"]),
            ]
        },
    )
    write(out / "replay.json", result)
    print("native PASS", online)


def relation(claim):
    import re

    for key, pattern in [
        ("modular", r"\\(?:mid|equiv|pmod)(?![A-Za-z])|整除|同余"),
        ("bound", r"[<>≤≥]|\\(?:leq?|geq?|lt|gt)(?![A-Za-z])"),
        ("equality", r"="),
    ]:
        if re.search(pattern, claim):
            return key
    return "other"
