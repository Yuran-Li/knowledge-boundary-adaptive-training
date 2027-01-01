"""Independent receipt, input, coefficient and pilot isolation checks. No dispatch."""

import ast
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.kbat.baseline import core
from src.kbat.common import digest, lines, read, sha, write


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def run(old, out, grpo, rq2, data, legacy):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""

    def group(x):
        d = defaultdict(list)
        for v in x:
            d[int(v["step"])].append(v)
        return d

    raw = group(rows(legacy / "native_grpo.csv"))
    batches = rows(out / "coefficients.csv")
    assert len(raw) == len(batches) == 128
    proportion = []
    num = den = 0
    for k, b in enumerate(batches, 1):
        r = raw[k]
        assert len(r) == len({v["qid"] for v in r}) == 16
        m = [v for v in r if v["state"] == "M"]
        z = [v for v in r if v["state"] == "Z"]
        assert sum(int(v["supervised"]) for v in m) == int(b["G_tokens"]) and sum(
            float(v["tokens"]) * 8 for v in z
        ) == int(b["D_tokens"])
        assert sum(int(v["success"]) + int(v["wrong"]) for v in m) == int(b["G_slots"])
        M = len(m)
        Z = len(z)
        tot = M + Z
        assert M == int(b["M"]) and Z == int(b["Z"])
        assert int(b["All"]) == sum(x["state"] == "A" for x in r)
        if Z:
            proportion.append(M / tot)
            num += M
            den += tot
        for meth, (gm, zd) in {
            "native_joint": (tot, tot),
            "separate": (M, Z),
            "preserve_grpo": (M, tot),
        }.items():
            wg = sum(1 / gm for _ in m)
            wd = sum(1 / zd for _ in z)
            assert (
                abs(wg - float(b[meth + "_G"])) < 1e-12
                and abs(wd - float(b[meth + "_D"])) < 1e-12
            )
            assert abs(wd / wg - float(b[meth + "_ratio"])) < 1e-12
    assert (
        len(proportion) == 124
        and min(proportion) == 0.375
        and round(np.mean(proportion), 4) == 0.7071
    )
    audit = read(out / "state_audit.json")
    assert len(audit["batches"]) == 24 and audit["selection"] == sha(
        out / "selection.json"
    )
    base = read(data / "plan.json")
    overlay = read(out / "shared.json")
    assert overlay["base_plan"] == sha(data / "plan.json") and overlay[
        "order"
    ] == digest(base["batches"])
    assert (
        sha(Path(__file__).resolve().parents[2] / "scripts/online_f2_shared.py")
        == overlay["adapter_sha"]
    )
    tok = core.tokenizer(core.Q)
    masks = changes = changed_pos = teacher = 0
    qs = set()
    n = 0
    slot_counts = Counter()
    panel = {v["qid"]: v for v in lines(rq2 / "panel.jsonl")}
    assert len(panel) == 184
    states = {v["key"]: v for v in lines(rq2 / "final/states.jsonl")}
    for q, doc in panel.items():
        raw = read(data / "inputs" / q)
        pick = overlay["picks"][q]
        assert pick in {r["pi"] for r in raw["rows"]}
        assert raw["x"] == core.encode(tok, core.Q, doc["question"])
        expected = set(
            states[next(r["key"] for r in raw["rows"] if r["pi"] == pick)]["PI_nodes"]
        )
        node = {x["id"]: x for x in doc["dag"]["nodes"]}
        ordered = []
        complete = set()
        while len(complete) < len(node):
            layer = [
                k
                for k, x in node.items()
                if k not in complete and not set(x["parents"]) - complete
            ]
            assert layer
            ordered.extend(layer)
            complete.update(layer)
        ids = {k: i for i, k in enumerate([v for v in ordered if v in expected], 1)}
        text = []
        for k, i in ids.items():
            v = node[k]
            parents = sorted(ids[x] for x in v["parents"])
            line = f"[{i}] " + v["claim"].strip()
            if parents:
                line += " (requires " + ", ".join(f"[{p}]" for p in parents) + ")"
            text.append(line)
        prompt = core.encode(
            tok, core.Q, doc["question"] + base["config"]["wrapper"] + "\n".join(text)
        )
        assert prompt == raw["pi"][pick] and digest(prompt) == pick
        for r in raw["rows"]:
            assert (
                r["mask"] == [1] * len(r["y"])
                and digest(bytes(r["mask"])) == r["mask_sha"]
            )
            if pick != r["pi"]:
                changes += 1
                changed_pos += r["N"]
                qs.add(q)
            masks += r["N"]
            teacher += len(prompt)
            n += 1
            slot_counts[r["key"]] += 1
    assert (n, len(slot_counts), masks, len(qs), changes, changed_pos) == (
        1472,
        1472,
        7171001,
        65,
        179,
        995510,
    )
    pin = read(out / "luna/manifest.json")
    usage = Counter()
    sent = Counter()
    completions = Counter()
    for uid, r in pin.items():
        for item in r["items"]:
            rec = panel[item["qid"]]
            student = rec["attempts"][item["slot"]]
            pkt = read(old / "pilot/requests" / (item["request"] + ".json"))
            assert digest(pkt) == item["input"] and set(pkt) == {
                "instructions",
                "targets",
                "student",
                "question",
            }
            assert (
                pkt["question"] == rec["question"] and pkt["student"] == student["text"]
            )
            assert all(
                set(x) == {"id", "parents", "claim", "criterion", "equivalence"}
                for x in pkt["targets"]
            )
            usage[r["mode"]] += len(pkt["targets"])
            sent[r["mode"], item["request"]] += 1
        assert len({i["qid"] for i in r["items"]}) == 1
        if (out / "luna/attempt" / (uid + ".json")).exists():
            completions["attempt"] += 1
    assert (
        len(sent) == 256
        and max(sent.values()) == 1
        and usage == {"group": 568, "single": 568}
    )
    assert sum(v["reserved"] for v in pin.values()) <= 10**9
    scores = rows(out / "pilot_slots.csv")
    for r in scores:
        assert int(r["exact"]) == int(r["prompt"]) == (r["ref"] == r["pred"])
    # Recompute the ancestor closure to a fixed point without the production graph methods.
    gold = {item["request"]: item for item in read(old / "pilot/private-index.json")}
    guesses = defaultdict(dict)
    for label in rows(old / "judgments.csv"):
        guesses[label["qid"], int(label["slot"])][label["node"]] = label["pred"]
    observed = {(r["mode"], r["request"]): r for r in scores}
    assert len(observed) == len(scores)
    bins = Counter()
    for key, item in gold.items():
        q = item["qid"]
        slot = item["slot"]
        v = panel[q]
        dependencies = {t["id"]: set(t["parents"]) for t in v["dag"]["nodes"]}

        def visible(yes):
            reachable = set(yes)
            while True:
                remaining = {x for x in reachable if dependencies[x] <= reachable}
                if remaining == reachable:
                    break
                reachable = remaining
            frontier = {
                x for x, p in dependencies.items() if p <= reachable
            } - reachable
            return reachable, frontier

        truth = {
            k for k, r in v["attempts"][slot]["marks"].items() if r["label"] == "YES"
        }
        goal, edge = visible(truth)
        pattern = guesses[q, slot]
        assert set(pattern) == set(dependencies)
        for k, val in pattern.items():
            if val in ("Y", "P", "N"):
                bins[k in truth, val == "Y"] += 1
        for mode in ("static", "qwen"):
            if mode == "qwen" and not set(pattern.values()) <= {"Y", "P", "N"}:
                assert (mode, key) not in observed
                continue
            r = observed[mode, key]
            reach, front = visible(
                {k for k, x in pattern.items() if x == "Y"} if mode == "qwen" else set()
            )
            assert (
                set(ast.literal_eval(r["ref"])) == goal | edge
                and set(ast.literal_eval(r["pred"])) == reach | front
            )
            if mode == "qwen":
                assert int(r["r_exact"]) == (goal == reach) and int(r["f_exact"]) == (
                    edge == front
                )
    # Audit raw receipts independently of the queue parser and fee helper.
    ledger = out / "luna"
    extra = read(ledger / "repairs.json") if (ledger / "repairs.json").exists() else {}
    paid = reserve = 0
    passed = set()
    calls = Counter()
    for uid, item in {**pin, **extra}.items():
        file = ledger / "receipt" / (uid + ".json")
        if not file.exists():
            if (ledger / "attempt" / file.name).exists():
                reserve += item["reserved"]
            continue
        calls[item["mode"]] += 1
        receipt = read(file)
        assert (
            receipt["input_hash"] == item["input_hash"]
            and read(ledger / "attempt" / file.name)["reserved"] == item["reserved"]
        )
        reply = receipt.get("reply", {})
        if "usage" not in reply:
            reserve += item["reserved"]
            continue
        usage = reply["usage"]
        cache = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        assert reply["model"] == "gpt-6-luna" and usage["prompt_tokens"] <= 272000
        fee = (
            usage["prompt_tokens"] * 100 - cache * 90 + usage["completion_tokens"] * 500
        )
        assert 0 <= fee <= item["reserved"]
        paid += fee
        c = reply["choices"][0]
        if c["finish_reason"] != "stop":
            continue
        obj = json.loads(c["message"]["content"])
        for idx, x in enumerate(item["items"]):
            if item["mode"] == "group":
                packet = obj["answers"]["s" + str(idx)]
            else:
                packet = obj
            answer = packet.get("labels", packet)
            assert set(answer) == set(item["nodes"])
            q = x["qid"]
            v = panel[q]
            dependencies = {t["id"]: set(t["parents"]) for t in v["dag"]["nodes"]}
            rr, fr = visible({k for k, t in answer.items() if t == "YES"})
            key = (item["mode"], x["request"])
            assert key not in passed
            passed.add(key)
            if "UNKNOWN" not in answer.values():
                assert rr | fr == set(ast.literal_eval(observed[key]["pred"]))
    assert paid + reserve <= 10**9
    assert (
        abs(
            (paid + reserve) / 1e9
            - read(ledger / "status.json")["usd_including_unknown"]
        )
        < 1e-10
    )
    if len(passed) == 256:
        assert all(
            (mode, rid) in passed for mode in ("single", "group") for rid in gold
        )
        assert set(extra.keys()).isdisjoint(pin.keys())
        for r in rows(out / "pilot_pairs.csv"):
            l, rhs = r["first"], r["second"]
            dif = defaultdict(list)
            for rid, x in gold.items():
                if (l, rid) in observed and (rhs, rid) in observed:
                    dif[x["qid"]].append(
                        int(observed[l, rid]["exact"])
                        - int(observed[rhs, rid]["exact"])
                    )
            assert (
                abs(np.mean([np.mean(v) for v in dif.values()]) - float(r["delta"]))
                < 1e-12
            )
    qm = next(v for v in rows(out / "pilot_metrics.csv") if v["mode"] == "qwen")
    assert tuple(int(qm[k]) for k in ("tp", "fp", "fn", "tn")) == tuple(
        bins[b] for b in ((1, 1), (0, 1), (1, 0), (0, 0))
    )
    import torch

    scalars = rows(out / "pure_dilution.csv")
    assert len(scalars) == 128
    for h in scalars:
        g = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
        for k, end in (("before", "pure_post"), ("diluted", "diluted_post")):
            g.grad = torch.full_like(g, float(h[k]))
            torch.nn.utils.clip_grad_norm_([g], 0.1)
            assert abs(float(g.grad) - float(h[end])) < 1e-12
    post = [float(x["post_retention"]) for x in scalars if int(x["Z"])]
    assert len(post) == 124
    if (out / "historical_adam.csv").exists():
        hist = rows(out / "historical_adam.csv")
        assert len(hist) == 12
        assert (
            max(abs(float(x["delta"]) - float(x["logged_delta"])) for x in hist) < 1e-7
        )
        assert max(float(x["absolute_error"]) for x in hist) < 1e-7
    # Independent torch implementation for the two frozen direct spot checks.
    torch.set_num_threads(3)
    train = Path(read(rq2 / "source_manifest.json")["train"])
    selection = read(out / "selection.json")
    real_checks = []
    for idx in selection["direct_primary_indices"]:
        item = selection["primary"][idx]
        step = item["step"]
        h = next(row for row in hist if int(row["step"]) == step)

        def get(n):
            return torch.load(
                train / f"state-{n:03}.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )

        old_state = get(step - 1)
        new_state = get(step)
        # All source tensors remain read-only. The optimizer mutates only fresh CPU copies.
        old_opt = old_state["optimizer"]
        beta = old_opt["param_groups"][0]["betas"][0]
        orig = list(old_state["adapter"].values())
        gradients = [
            (r["exp_avg"] - beta * old_opt["state"][k]["exp_avg"]) / (1 - beta)
            for k, r in sorted(new_state["optimizer"]["state"].items())
        ]
        ds = []
        cpu_roundoff = []
        for scale in (1.0, (item["M"] + item["Z"]) / item["M"]):
            params = [torch.nn.Parameter(v.clone()) for v in orig]
            opt = torch.optim.AdamW(params, foreach=False)
            for v, u in zip(params, gradients, strict=True):
                v.grad = u * scale
            # Historical norm used CUDA reductions. Audit against independent FP64,
            # and report CPU float32 reduction drift separately.
            fp64 = torch.stack(
                [v.grad.norm(dtype=torch.float64) for v in params]
            ).norm()
            assert abs(float(fp64) - float(h["pre_norm"]) * scale) < 1e-6
            mag = torch.nn.utils.clip_grad_norm_(params, 0.1, error_if_nonfinite=True)
            cpu_roundoff.append(float(mag) - float(fp64))
            assert (float(mag) > 0.1) == (float(fp64) > 0.1)
            import copy

            opt.load_state_dict(copy.deepcopy(old_opt))
            opt.step()
            ds.append(
                torch.cat(
                    [
                        (x.detach() - v).reshape(-1)
                        for x, v in zip(params, orig, strict=True)
                    ]
                )
            )
            del params, opt
        ref, alt = [t.double() for t in ds]
        distance = float((alt - ref).norm() / ref.norm())
        cosine = float((ref @ alt) / ref.norm() / alt.norm())
        assert (
            abs(cosine - float(h["adam_cos"])) < 1e-6
            and abs(distance - float(h["adam_relative"])) < 1e-5
        )
        real_checks.append(
            dict(step=step, cos=cosine, relative=distance, cpu_norm_drift=cpu_roundoff)
        )
        del gradients, old_state, new_state, old_opt, orig, ds, ref, alt
    d = dict(
        coefficient_check="PASS",
        archived_scale_checks=real_checks,
        qwen_valid_nodes=sum(bins.values()),
        post_retention=float(np.mean(post)),
        mean=np.mean(proportion),
        weighted=num / den,
        shared_teacher_tokens=teacher / n,
        slots=n,
        affected=changed_pos,
        pilot_identity="PASS",
        pilot_attempts=sum(calls.values()),
        queries_by_mode=dict(calls),
        valid_responses=len(passed),
        usage_usd=paid / 1e9,
        unknown_reserved=reserve / 1e9,
        reserved_usd=sum(v["reserved"] for v in pin.values()) / 1e9,
        states=24,
    )
    write(out / "independent.json", d)
    print(d)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
