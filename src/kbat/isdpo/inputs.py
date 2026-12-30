"""G8 inputs and reuse policy. The runtime owns files, vLLM and worker lifetimes."""

import math
import torch
from ..baseline.state import trajectory_key
from ..common import digest, check
from ..prompts import render
from ..orchestration.interfaces import Slot


def encode(tok, row, cfg):
    problem, solution = row["problem"], row["verified_solution"]
    check(isinstance(solution, str) and solution.strip(), "verified solution")
    x, h = [
        tok.encode(render(tok, prompt), add_special_tokens=False)
        for prompt in (problem, problem + cfg["wrapper"] + solution)
    ]
    check(
        len(x) + 8192 <= 10240 and len(h) <= 6144 and len(h) + 8192 <= 262144,
        "untruncated G8",
    )
    return x, h


def slots(cfg, pairs, step, version):
    check(1 <= step <= cfg["steps"] and len(pairs) == 16, "batch cursor")
    return [
        Slot(
            trajectory_key(None, cfg, step, version, j, x),
            x,
            cfg["rollout_seed"] + 128 * (step - 1) + j,
        )
        for j, (x, _) in enumerate(pair for pair in pairs for _ in range(8))
    ]


def shared_answers(
    recipe, step, version, binding, items, lookup, *, siblings=None, first_only=False
):
    """lookup returns verified commit, step row, binding, claims and signed records."""
    if step != 1 and (first_only or recipe.reuse == "shared_first"):
        return {}
    shared = {}
    # Baselines permit a cold first step. Both I variants require all 128 shared.
    baseline = recipe.reuse == "baseline_bind"
    arms = ("M1-1024", "M1-F-1024", "GRPO-only-1024")
    sources = siblings(step) if baseline else (lookup(step, arm) for arm in arms)
    for source in sources:
        if source["commit"]["before"] != version:
            check(step != 1, "different initial LoRA")
            continue
        check(
            source["bound"] == binding
            and source["row"]["keys"] == binding["keys"]
            and source["row_sha"] == source["commit"]["row"],
            "history binding",
        )
        for slot in items:
            k = slot.key
            if k not in source["claims"]:
                continue
            check(
                source["claims"][k]
                == dict(
                    seed=slot.seed,
                    version=version,
                    prompt=digest(slot.prompt),
                    step=step,
                ),
                "history claim",
            )
            rec = source["records"][k]
            check(
                rec["sha"] == digest(rec["record"])
                and rec["record"]["adapter_sha"] == binding["adapter"],
                "history record",
            )
            check(shared.setdefault(k, rec) == rec, "conflicting shared answer")
        if len(shared) == 128:
            return shared
    check((baseline and not first_only) or step != 1, "missing shared initial batch")
    return shared


def validate_rollout(items, batch, step, fp, shared):
    check(batch.adapter_sha == fp and len(batch.answers) == 128, "rollout version")
    for j, (slot, y) in enumerate(zip(items, batch.answers, strict=True)):
        envelope = batch.evidence[j]["sample"]
        if slot.key in shared:
            check(envelope == shared[slot.key], "reused answer drift")
        r = envelope["record"]
        check(
            digest(r) == envelope["sha"]
            and r["key"] == slot.key
            and r["token_ids"] == y,
            "slot identity",
        )
        check(
            (r["seed"], r["prompt_sha"], r["cap"], r["adapter_sha"], r["lora_id"])
            == (slot.seed, digest(slot.prompt), 8192, fp, step),
            "sample binding",
        )
        check(
            0 < len(y) <= 8192
            and min(y) >= 0
            and max(y) < 151936
            and not set(y[:-1]) & {151645, 151643},
            "response",
        )
        check(
            r["finish"] in ("length", "stop")
            and (r["finish"] != "length" or len(y) == 8192)
            and (
                y[-1] in (151645, 151643) or len(y) == 8192 and r["finish"] == "length"
            ),
            "stop",
        )


@torch.no_grad()
def old_probabilities(jobs, items, batch, step, prefill, *, width=4):
    """Keep raw actor LPs. Missing shared, unclaimed step-one slots alone permit prefill."""
    grouped = [[] for _ in range(width)]
    records = {}
    fp = batch.adapter_sha
    for j, x, _, y, w in jobs:
        if w != "SDPO":
            continue
        evidence = batch.evidence[j]
        if evidence.get("raw") is None:
            check(
                step == 1
                and not evidence["claimed"]
                and evidence["sample"]["record"]["adapter_sha"] == fp,
                "raw LP missing",
            )
            grouped[j % width].append((j, x, y))
        else:
            records[j] = evidence["raw"]
    for rank, group in enumerate(grouped):
        if not group:
            continue
        values = prefill(rank, fp, [(x, y) for _, x, y in group])
        for (j, x, y), lp in zip(group, values, strict=True):
            records[j] = dict(
                key=items[j].key,
                adapter=fp,
                ids=digest(y),
                prompt=digest(x),
                lp=lp,
                source="vllm_v1_prefill",
            )
    result, sources = {}, {}
    for j, x, _, y, w in jobs:
        if w != "SDPO":
            continue
        r = records[j]
        check(
            (r["key"], r["adapter"], r["ids"], r["prompt"])
            == (items[j].key, fp, digest(y), digest(x)),
            "raw LP identity",
        )
        check(
            len(r["lp"]) == len(y)
            and all(math.isfinite(z) and z <= 1e-5 for z in r["lp"])
            and r["source"] in ("vllm_v1_prefill", "vllm_v1_raw"),
            "invalid raw LP",
        )
        result[j] = r["lp"]
        sources[j] = r["source"]
    return result, sources


@torch.no_grad()
def prefill_logprobs(x, y, logits):
    """CPU-testable contract for rawprob.prefill. No sampling, no temperature filter."""
    check(x and y and len(x) + len(y) - 1 <= 10240, "prefill length")
    z = logits(x + y[:-1])[len(x) - 1 :]
    check(len(z) == len(y), "response span")
    ids = torch.tensor(y, device=z.device)
    return z.float().log_softmax(-1).gather(1, ids[:, None]).flatten().tolist()
