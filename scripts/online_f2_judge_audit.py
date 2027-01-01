"""Read-only evaluation with paired question bootstrap. Never dispatch requests."""

import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.scientific_config import resolve
from src.kbat.baseline import core, loader
from src.kbat.common import digest, js, lines, read, sha, write
from src.kbat.online_f2.knowledge import Prompts, load_bank


def table(path, rows):
    if not rows:
        return
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def jack(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def confidence(x):
    values = np.array(x)
    draws = np.random.Generator(np.random.PCG64(42)).integers(
        0, len(x), (10000, len(x))
    )
    return np.quantile(values[draws].mean(1), [0.025, 0.975]).tolist()


def audit(out, prior, rq2):
    p = out / "luna"
    manifest = read(p / "manifest.json")
    roster = read(prior / "pilot/private-index.json")
    assert (
        len(manifest) == 144
        and len(roster) == 128
        and len({a["qid"] for a in roster}) == 16
    )
    records = {r["request"]: r for r in roster}
    _, plan = resolve("m1-f")
    cfg = plan["recipe"]
    tok = core.tokenizer(core.Q)
    graphs = load_bank(
        loader.dataset(cfg)[0],
        prior / "bank.json",
        complete=False,
        graph_root=rq2 / "graphs",
    )
    prompts = Prompts(tok, cfg["wrapper"])
    data = {
        x["qid"]: x
        for x in lines(rq2 / "panel.jsonl")
        if x["qid"] in {v["qid"] for v in roster}
    }
    slots = {(r["qid"], int(r["slot"])): r for r in rows(prior / "disclosures.csv")}
    pred = defaultdict(dict)
    tally = defaultdict(list)
    billing = []
    requests = defaultdict(set)
    extra = read(p / "repairs.json") if (p / "repairs.json").exists() else {}
    for uid, j in list(manifest.items()) + list(extra.items()):
        mode = j["mode"]
        ids = [v["request"] for v in j["items"]]
        if uid in extra:
            parent = j["parent"]
            assert uid == digest(["retry-once-v1", parent, j["input_hash"]])
            assert (
                j["items"] == manifest[parent]["items"]
                and j["nodes"] == manifest[parent]["nodes"]
            )
            assert read(p / "settled" / (parent + ".json"))["status"] != "OK"
        else:
            assert uid == digest([mode, j["input_hash"], ids]) and len(ids) == (
                1 if mode == "single" else 8
            )
            assert not requests[mode].intersection(ids)
            requests[mode].update(ids)
        assert len({records[i]["qid"] for i in ids}) == 1
        f = p / "settled" / (uid + ".json")
        if not f.exists():
            continue
        rec = read(f)
        raw = p / "receipt" / f.name
        assert sha(raw) == rec["receipt"]
        receipt = read(raw)
        assert receipt["input_hash"] == j["input_hash"]
        fee = rec["fee"]
        reply = receipt.get("reply", {})
        if rec["status"] == "OK":
            assert (
                reply["model"] == "gpt-6-luna"
                and reply["choices"][0]["finish_reason"] == "stop"
            )
            decoded = json.loads(reply["choices"][0]["message"]["content"])
            for k, id_ in enumerate(ids):
                obj = decoded if mode == "single" else decoded["answers"][f"s{k}"]
                lab = obj if set(obj) == set(j["nodes"]) else obj["labels"]
                assert lab == rec["labels"][id_] and set(lab) == set(j["nodes"])
                pred[mode][id_] = lab
        if fee.get("estimated_usd") is not None:
            u = reply["usage"]
            i = u["prompt_tokens"]
            o = u["completion_tokens"]
            cache = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            price = (100, 10, 500) if i <= 272000 else (200, 20, 750)
            assert (i - cache) * price[0] + cache * price[1] + o * price[2] == rec[
                "cost"
            ]
        tally[mode].append(
            dict(
                status=rec["status"],
                retry=int(uid in extra),
                seconds=rec["seconds"],
                start=receipt["start"],
                cost=rec["cost"] / 1e9,
                i=fee.get("input_tokens") or 0,
                o=fee.get("output_tokens") or 0,
            )
        )
    assert requests["single"] == requests["group"] == set(records)
    for mode, seq in tally.items():
        wall = max(x["start"] + x["seconds"] for x in seq) - min(
            x["start"] for x in seq
        )
        active_time = 0.0
        last = 0.0
        for x in sorted(seq, key=lambda a: a["start"]):
            end = x["start"] + x["seconds"]
            active_time += max(0.0, end - max(last, x["start"]))
            last = max(last, end)
        billing.append(
            dict(
                mode=mode,
                requests=len(seq),
                retries=sum(x["retry"] for x in seq),
                ok=sum(x["status"] == "OK" for x in seq),
                inputs=sum(x["i"] for x in seq),
                outputs=sum(x["o"] for x in seq),
                usd_or_reserve=sum(x["cost"] for x in seq),
                p50=np.median([x["seconds"] for x in seq]),
                p95=np.quantile([x["seconds"] for x in seq], 0.95),
                wall=wall,
                qps=len(seq) / wall,
                active_time=active_time,
                active_qps=len(seq) / active_time,
                failures=sum(x["status"] != "OK" for x in seq),
                unbilled=sum(x["i"] == 0 for x in seq),
                usage_usd=sum(x["cost"] for x in seq if x["i"]),
                unknown_reserved=sum(x["cost"] for x in seq if not x["i"]),
            )
        )
    # Reuse each logical request's measured service time including its technical retry.
    # Assumes iid latency, no overlap between training steps, no terminal/key wait.
    estimates = []
    for mode in ["single", "group"]:
        requests0 = {i: 0.0 for i, v in manifest.items() if v["mode"] == mode}
        ok = set()
        for i, v in {**manifest, **extra}.items():
            q = p / "settled" / (i + ".json")
            if v["mode"] != mode or not q.exists():
                continue
            h = read(q)
            target = v.get("parent", i)
            requests0[target] += h["seconds"]
            if h["status"] == "OK":
                ok.add(target)
        if set(requests0) != ok:
            continue
        rng = np.random.Generator(np.random.PCG64(42))
        for capacity in [8, 32, 48]:
            elapsed = np.zeros(2000)
            for batch in rows(out / "coefficients.csv"):
                n = int(batch["Z"]) * (8 if mode == "single" else 1)
                if not n:
                    continue
                samples = rng.choice(list(requests0.values()), (len(elapsed), n))
                load = np.zeros((len(elapsed), min(capacity, n)))
                ix = np.arange(len(load))
                for j in range(n):
                    load[ix, load.argmin(1)] += samples[:, j]
                elapsed += load.max(1)
            estimates.append(
                dict(
                    mode=mode,
                    concurrency=capacity,
                    mean_s=elapsed.mean(),
                    p10_s=np.quantile(elapsed, 0.1),
                    p90_s=np.quantile(elapsed, 0.9),
                    idle_usd=elapsed.mean() * 6.009 / 3600,
                )
            )
    table(out / "judge_latency_scenarios.csv", estimates)
    table(out / "pilot_fees.csv", billing)
    qwen = defaultdict(dict)
    for r in rows(prior / "judgments.csv"):
        if r["qid"] in data:
            qwen[r["qid"], int(r["slot"])][r["node"]] = {
                "Y": "YES",
                "P": "PARTIAL",
                "N": "NO",
                "X": "X",
                "U": "UNKNOWN",
            }[r["pred"]]
    entries = []
    metrics = []
    conf = []
    pairs = []
    tags = []
    for mode in ["static", "qwen", "single", "group"]:
        matrix = Counter()
        byq = defaultdict(list)
        for rid, item in records.items():
            q = item["qid"]
            slot = item["slot"]
            g = graphs[q]
            r = slots[q, slot]
            target = frozenset(json.loads(r["p"]))
            ref = data[q]["attempts"][slot]["marks"]
            assert set(ref) == set(g.order)
            if mode == "static":
                actual = g.static()
                rr = ff = None
            else:
                lab = qwen[q, slot] if mode == "qwen" else pred[mode].get(rid)
                if not lab:
                    continue
                for k in g.order:
                    matrix[(ref[k]["label"], lab[k])] += 1
                    tags.append(
                        dict(
                            mode=mode,
                            request=rid,
                            node=k,
                            gold=ref[k]["label"],
                            pred=lab[k],
                        )
                    )
                if not set(lab.values()) <= {"YES", "PARTIAL", "NO"}:
                    continue
                rr, ff = g.reveal(lab)
                actual = rr | ff
            h = prompts.get(g, actual)[0]
            x = prompts.get(g, target)[0]
            assert (
                (h == x) == (target == actual) == (g.render(actual) == g.render(target))
            )
            over = bool(actual - target)
            under = bool(target - actual)
            d = dict(
                mode=mode,
                qid=q,
                slot=slot,
                request=rid,
                N=int(r["N"]),
                ref=sorted(target),
                pred=sorted(actual),
                exact=int(actual == target),
                prompt=int(h == x),
                jaccard=jack(actual, target),
                over=int(over and not under),
                under=int(under and not over),
                both=int(under and over),
            )
            for key, guess in [("r", rr), ("f", ff)]:
                gold = set(json.loads(r[key]))
                d[key + "_exact"] = int(guess == gold) if guess is not None else None
                d[key + "_jac"] = jack(guess, gold) if guess is not None else None
            entries.append(d)
            byq[q].append(d)
        flat = [v for seq in byq.values() for v in seq]
        if not flat:
            continue
        stats = Counter()
        for seq in byq.values():
            if len(seq) == 8:
                a = len({tuple(v["ref"]) for v in seq}) > 1
                b = len({tuple(v["pred"]) for v in seq}) > 1
                stats[a, b] += 1
        # Undefined predictions remain technical missing values. Never treat them as NO.
        valid = {
            (y, x): n for (y, x), n in matrix.items() if x in {"YES", "PARTIAL", "NO"}
        }
        tp = sum(v for (y, x), v in valid.items() if y == x == "YES")
        fp = sum(v for (y, x), v in valid.items() if y != "YES" and x == "YES")
        fn = sum(v for (y, x), v in valid.items() if y == "YES" and x != "YES")
        tn = sum(valid.values()) - tp - fp - fn

        def ratio(x, y):
            return x / y if y else None

        detail = dict(
            mode=mode,
            n=len(flat),
            nodes=sum(matrix.values()),
            valid_nodes=sum(valid.values()),
            unresolved_nodes=sum(matrix.values()) - sum(valid.values()),
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            precision=ratio(tp, tp + fp),
            recall=ratio(tp, tp + fn),
            f1=ratio(2 * tp, 2 * tp + fp + fn),
            fpr=ratio(fp, fp + tn),
            preserve=stats[1, 1],
            flatten=stats[1, 0],
            spurious=stats[0, 1],
            same=stats[0, 0],
        )
        for k in [
            "exact",
            "prompt",
            "jaccard",
            "over",
            "under",
            "both",
            "r_exact",
            "r_jac",
            "f_exact",
            "f_jac",
        ]:
            detail[k] = (
                np.mean([r[k] for r in flat]) if flat[0][k] is not None else None
            )
        qmeans = [np.mean([r["exact"] for r in seq]) for seq in byq.values()]
        detail["equal_question"] = np.mean(qmeans)
        detail["low"], detail["high"] = confidence(qmeans)
        detail["lower_full"] = sum(x["exact"] for x in flat) / 128
        detail["upper_full"] = detail["lower_full"] + (128 - len(flat)) / 128
        metrics.append(detail)
        conf.extend(
            dict(mode=mode, ref=k[0], prediction=k[1], n=v)
            for k, v in sorted(matrix.items())
        )
    for aa, bb in [
        ("single", "group"),
        ("single", "qwen"),
        ("single", "static"),
        ("group", "qwen"),
        ("group", "static"),
        ("qwen", "static"),
    ]:
        left = {r["request"]: r for r in entries if r["mode"] == aa}
        right = {r["request"]: r for r in entries if r["mode"] == bb}
        delta = defaultdict(list)
        changes = 0
        for k in sorted(left.keys() & right.keys()):
            delta[left[k]["qid"]].append(left[k]["exact"] - right[k]["exact"])
            changes += left[k]["pred"] != right[k]["pred"]
        if delta:
            x = [np.mean(z) for z in delta.values()]
            lo, hi = confidence(x)
            pairs.append(
                dict(
                    first=aa,
                    second=bb,
                    n=sum(map(len, delta.values())),
                    questions=len(x),
                    changed=changes,
                    delta=float(np.mean(x)),
                    low=lo,
                    high=hi,
                )
            )
    # Separate diagnosis of changes within the same target and the same question.
    labels = {(r["mode"], r["request"], r["node"]): r for r in tags}
    paired = []
    for q in sorted(data):
        c = Counter()
        slots_q = [k for k, v in records.items() if v["qid"] == q]
        for rid in slots_q:
            for node in graphs[q].order:
                x = labels.get(("single", rid, node))
                y = labels.get(("group", rid, node))
                if not x or not y:
                    continue
                assert x["gold"] == y["gold"]
                c["n"] += 1
                c["change"] += x["pred"] != y["pred"]
                c["lost"] += x["pred"] == x["gold"] != y["pred"]
                c["gained"] += y["pred"] == y["gold"] != x["pred"]
        if c["n"]:
            paired.append(
                dict(
                    qid=q,
                    n=c["n"],
                    change=c["change"],
                    lost=c["lost"],
                    gained=c["gained"],
                )
            )
    table(out / "paired_nodes.csv", paired)
    table(out / "pilot_pairs.csv", pairs)
    table(out / "pilot_metrics.csv", metrics)
    table(out / "pilot_confusion.csv", conf)
    table(out / "pilot_slots.csv", entries)
    table(out / "pilot_nodes.csv", tags)
    print(
        [(x["mode"], x["n"], x["exact"], x["preserve"], x["flatten"]) for x in metrics]
    )


def costs(out, prior, rq2):
    tok = core.tokenizer(core.Q)
    size = lambda s: len(tok.encode(s, add_special_tokens=False).ids)
    train = {
        r["id"]: r
        for r in lines(Path(read(rq2 / "source_manifest.json")["data"]) / "train.jsonl")
    }
    seen = set(read(prior / "bank.json")["graphs"])
    absent = sorted(train.keys() - seen)
    first = {}
    for v in rows(prior / "routes.csv"):
        if v["state"] == "Z" and v["dag"] == "0":
            first.setdefault(v["qid"], int(v["step"]))
    assert len(first) == 89 and len(absent) == 840
    outputs = [size(js(r["dag"])) for r in lines(rq2 / "panel.jsonl")]
    raw = {
        q: size(train[q]["problem"]) + size(train[q]["verified_solution"])
        for q in absent
    }
    assert not set(first) - set(absent)
    stats = []
    for label, qs, wait in [
        ("all840", absent, 0),
        ("first89", list(first), 0),
        ("89_plus_first_use", list(first), 0),
        ("dynamic_only", list(first), len(set(first.values()))),
    ]:
        for scenario, instruction, output, latency in [
            ("low", 500, np.quantile(outputs, 0.25), 10),
            ("mid", 1000, np.mean(outputs), 30),
            ("high", 2000, np.quantile(outputs, 0.9) * 2, 90),
        ]:
            i = sum(raw[q] for q in qs) + instruction * len(qs)
            o = round(output * len(qs))
            stats.append(
                dict(
                    plan=label,
                    scenario=scenario,
                    requests=len(qs),
                    inputs=i,
                    outputs=o,
                    usd=(i * 0.1 + o * 0.5) / 1e6,
                    peak=max(Counter(first.values()).values()) if wait else 8,
                    online_waves=wait,
                    online_seconds=wait * latency,
                    gpu_idle_usd=wait * latency * 6.009 / 3600,
                    offline_waves=0 if wait else math.ceil(len(qs) / 8),
                )
            )
    table(out / "dag_cost.csv", stats)
    write(
        out / "dag_basis.json",
        dict(
            mean_dag_tokens=float(np.mean(outputs)),
            q25=float(np.quantile(outputs, 0.25)),
            q90=float(np.quantile(outputs, 0.9)),
            mean_missing_input=sum(raw.values()) / 840,
            first_steps=sorted(Counter(first.values()).items()),
        ),
    )
    if (out / "pilot_fees.csv").exists():
        batches = [int(x["Z"]) for x in rows(out / "coefficients.csv")]
        ans = []
        for v in rows(out / "pilot_fees.csv"):
            mult = 8 if v["mode"] == "single" else 1
            for jobs in [8, 32, 48]:
                waves = sum(math.ceil(z * mult / jobs) for z in batches)
                ans.append(
                    dict(
                        mode=v["mode"],
                        parallel=jobs,
                        waves=waves,
                        median_seconds=waves * float(v["p50"]),
                        slow_seconds=waves * float(v["p95"]),
                        usd=float(v["usd_or_reserve"])
                        * 349
                        * mult
                        / (int(v["requests"]) - int(v["retries"])),
                    )
                )
        table(out / "online_cost.csv", ans)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    args = list(map(Path, sys.argv[1:]))
    audit(*args)
    costs(*args)
