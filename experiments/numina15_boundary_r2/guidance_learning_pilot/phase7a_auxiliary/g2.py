"""G2 uses the C2 plan, plus one plain A2 demonstration at the A2 gate."""

# ruff: noqa: E402, I001
import importlib.util
import math
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase6b_eaft"))
from common_e2 import a, digest, load
import trainer5 as t
import objectives
import routing

C = HERE.parent / "phase5b_no_sft"
spec = importlib.util.spec_from_file_location("routing_c", C / "routing.py")
routing_c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(routing_c)
assert digest(C / "objectives.py") == digest(Path(objectives.__file__))


def config():
    cfg = load(HERE / "config.yaml")
    branch = cfg.pop("G2")
    assert cfg == a.config() and cfg["lambda_opsd"] == cfg["lambda_sft"] == 1
    assert branch["first"] == 251 and branch["last"] == 500
    assert 0 < branch["lambda_aux"] < math.inf
    return cfg, branch


def plan(state, batch, rewards, bank, within, coefficient):
    seed = a.seed(1, within, 0) + 987654
    visits, pool, cursor, picks = routing_c.plan(state, batch, rewards, bank, "C", seed)
    assert not picks and math.isfinite(coefficient) and coefficient >= 0
    if coefficient:
        for i, v in visits.items():
            prior = any(row["action"] == "OPSD" for row in state["history"][i])
            v["aux"] = routing.action(rewards[i], prior)[1] == "SFT"
            assert not v["aux"] or v["action"] == "OPSD"
    return visits, pool, cursor, picks


def examples(visits, roll, enc, bank, cfg, coefficient):
    work = t.examples(visits, [], roll, enc, bank, cfg)
    n = sum(v["action"] != "SKIP" for v in visits.values())
    assert len(work) == 8 * n
    # Append after C2 so every base microbatch keeps its original rank.
    for i, v in visits.items():
        if v.get("aux"):
            x, _, y = enc[i]
            assert y and coefficient > 0 and v["action"] == "OPSD"
            work.append(("SFT", i, x, x, y, 0.0, coefficient / n))
    return work


def summarize(visits, events, coefficient):
    active = sum(v["action"] != "SKIP" for v in visits.values())
    result = {}
    for i, v in visits.items():
        row = {}
        for kind in ("RLVR", "OPSD", "SFT"):
            values = [(loss, n) for j, k, loss, n in events if i == j and k == kind]
            count = (
                int(v.get("aux", False))
                if kind == "SFT"
                else 8 * int(v["action"] == kind)
            )
            assert len(values) == count and all(
                math.isfinite(x) and n > 0 for x, n in values
            )
            row[kind] = sum(x for x, n in values) / count if count else None
            row[kind + "_tokens"] = sum(n for x, n in values)
        row["weighted_aux"] = coefficient * (row["SFT"] or 0.0)
        row["joint"] = (row["RLVR"] or 0.0) + (row["OPSD"] or 0.0) + row["weighted_aux"]
        result[i] = row
    return result, active, sum(v["joint"] for v in result.values()) / max(1, active)


def shard(model, params, work, cfg, rank, world, diagnose=False):
    # Same global active-question denominator, response partition and SUM as trainer5.
    metrics, norms, stats = {}, {}, []
    mine = work[rank::world]
    for kind in ("RLVR", "OPSD", "SFT"):
        before = (
            [p.grad.clone() for p in params]
            if diagnose and any(t[0] == kind for t in work)
            else []
        )
        sums = torch.zeros(6, device=params[0].device)
        for k, i, x, h, y, adv, scale in mine:
            if k != kind:
                continue
            vals = objectives.backward(model, x, h, y, k, adv, scale, cfg)
            stats.append((i, k, vals[0], len(y)))
            sums[:3] += vals
            sums[3] += vals[0] * scale
            sums[4] += len(y)
            sums[5] += 1
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(sums)
        metrics[kind] = sums.tolist()
        if before:
            for g, p in zip(before, params, strict=True):
                g.neg_().add_(p.grad)
            t.sum_grads(before)
            norms[kind] = float(
                torch.stack([g.norm() ** 2 for g in before]).sum().sqrt()
            )
            del before
    return metrics, norms, [(i, k, float(v), n) for i, k, v, n in stats]
