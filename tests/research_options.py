"""CPU checks for researcher overrides, using the runtime's actual sharding and evaluation keys."""

from types import SimpleNamespace
import json
import torch
from src.kbat.common import ROOT, read, sha, check
from src.kbat.train import plan, dataset
from src.kbat.budget import resolve, order_for
from src.kbat.state import rate, sequences, rollout_seed, verify_state
from src.kbat.evaluation.runner import configured_rows, configure
from src.kbat.evaluation.protocol import requests, generation
from src.kbat.evaluation.metrics import metrics
from cpu_regression import rejects, Mini, TOL


def exercise(tmp):
    from src.kbat.runtime import calculate, encode_batch
    from src.kbat.objectives import aggregate, update_question
    from src.kbat.methods import method
    from transformers import AutoTokenizer
    from src.kbat.handoff import validate_base

    for arm in ("B1", "B2"):
        base = plan(arm)
        p = resolve(plan(arm), {})
        check(
            base["config"] == p["config"] and base["config_sha"] == p["config_sha"],
            "baseline drift",
        )
        rows, order, _ = dataset(p["config"])
        check(order == order_for(rows, p["config"]), "shuffle drift")
        b = resolve(plan(arm), dict(global_batch_size=16, epochs=3))
        check(
            (b["steps"], b["presentations"], b["online"])
            == (75, 1200, 1200 if arm == "B1" else 0),
            "rebatch",
        )
        check(resolve(plan(arm), dict(max_steps=200))["steps"] == 100, "epoch limit")
    p = resolve(
        plan("B1"),
        dict(
            seed=3,
            global_batch_size=4,
            group_size=3,
            train_gpus=2,
            rollout_gpus=2,
            max_steps=4,
            lr_scheduler="linear",
            warmup_steps=2,
            rollout_batch_size=2,
        ),
    )
    c = p["config"]
    rows, batches, _ = dataset(c)
    check(len(batches) == 4 and batches[0]["index"] != order[0]["index"][:4], "seed")
    check(
        p["accumulation"] == 6 and sequences(c) == 12 and p["online"] == 48,
        "rollout budget",
    )
    tok = AutoTokenizer.from_pretrained(str(validate_base(True)), local_files_only=True)
    pairs = encode_batch(method(c), tok, rows, batches[0], c)
    check(
        len(pairs) == 12 and pairs[:4] == pairs[4:8] == pairs[8:],
        "rollout across prompts",
    )
    check(
        len({rollout_seed(c, i, j) for i in range(1, 5) for j in range(12)}) == 48,
        "duplicate seeds",
    )
    check(
        [rate(c, i) for i in range(1, 5)] == [c["lr"] * x for x in (0.5, 1, 1, 0.5)],
        "schedule",
    )
    state = dict(
        run="study",
        config=c,
        version="v",
        step=2,
        cursor=2,
        method={"presentations": 8},
        sampler=2,
        schedule=dict(step=2, kind="linear", lr=c["lr"]),
    )
    verify_state(state, "study", c, 2, "v")
    rejects(
        lambda: verify_state(
            state | dict(method={"presentations": 24}), "study", c, 2, "v"
        ),
        "method/sampler",
    )
    # Two ranks, four distinct questions, three on-policy answers per question.
    w = torch.arange(36, dtype=torch.float32).reshape(6, 6) / 12
    teacher = w.flip(1)
    net = Mini(w, teacher)
    net.t.requires_grad_(False)
    jobs = [(j, [j % 4], [4], [j // 4, 5], 1.0) for j in range(12)]
    grads = torch.empty((12, w.numel()))
    for rank in (0, 1):
        calculate(net, [net.w], jobs[rank::2], True, grads)
    aggregate(grads, [net.w])
    ref = Mini(w, teacher)
    for j, x, h, y, weight in jobs:
        update_question(ref, x, h, y, True, 12, weight)
    check(torch.allclose(net.w.grad, ref.w.grad, rtol=0, atol=TOL), "group denominator")
    for opts, reason in [
        ({"group_size": 0}, "group_size"),
        ({"train_gpus": 3}, "topology"),
        ({"warmup_steps": 100}, "warmup"),
        ({"max_steps": 0}, "positive"),
        ({"top_p": 2}, "sampling"),
        ({"rollout_batch_size": 4}, "rollout_batch_size"),
        ({"guidance": "bad"}, "unknown guidance"),
    ]:
        rejects(lambda: resolve(plan("B1"), opts), reason)
    path = tmp / "data/train/custom/v1/train.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        "".join(
            json.dumps(dict(id=str(i), problem="toy", verified_solution="toy")) + "\n"
            for i in range(8)
        )
    )
    custom = c | dict(dataset="custom/v1", data_sha256=sha(path))
    check(len(dataset(custom, tmp)[1]) == 4, "custom order")
    path.write_text("{}")
    rejects(lambda: dataset(custom, tmp), "custom dataset digest")
    model = read(ROOT / "configs/baselines.json")["B0"]

    def keys(opts):
        a = SimpleNamespace(benchmarks=["MATH500"], suite="formal400", options=opts)
        cfg = configure(a)
        row = next(configured_rows(cfg))
        return [generation(model, x) for x in requests(row, cfg)]

    original = keys({})
    check(keys({"samples": 1}) == original[:1], "seed prefix")
    for opt in [dict(max_new_tokens=512), dict(temperature=0.6), dict(top_p=0.9)]:
        check(not set(original) & set(keys(opt)), "cache collision")
    rejects(lambda: keys(dict(samples=9)), "seed range")
    rejects(lambda: keys(dict(max_new_tokens=16385)), "native budget")
    z = metrics([dict(correct=True, eos=True, parsed=True, truncated=False, tokens=1)])
    check(z["avg"] == 1 and z["joint2"] is None, "K=1")
    return dict(
        rollouts=p["online"],
        updates=p["steps"],
        cache_keys="verified",
        default_order=True,
    )
