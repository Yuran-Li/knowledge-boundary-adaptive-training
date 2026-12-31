"""CPU only. Optional private inputs are paths, never bundled in the checkout."""

import sys
import os
import argparse
import tempfile
import json
import copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research/rq3_sft"))
import train
import expert
import tools
import kv_check
import torch
import runtime
import evaluation
from torch.nn.functional import one_hot
from tools import dig, read
from tokenizers import Tokenizer


def reject(fn):
    try:
        fn()
    except (AssertionError, ValueError, RuntimeError):
        return
    raise AssertionError("expected rejection")


def audit(items, refs, model):
    plan, rows, meta = items
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    ids = set()
    for path in refs.glob("Q*.json"):
        ref = read(path)
        q = ref["qid"]
        assert q not in ids
        ids.add(q)
        text = (
            "<|im_start|>system\n"
            + plan["config"]["system"]
            + "<|im_end|>\n<|im_start|>user\n"
            + ref["question"]
            + "<|im_end|>\n<|im_start|>assistant\n"
        )
        seq = tok.encode(
            text + ref["solution"] + "<|im_end|>", add_special_tokens=False
        ).ids
        row = rows[q]
        assert row["x"] == tok.encode(text, add_special_tokens=False).ids
        assert row["x"] + row["y"] == seq and row["y"][-1] == 151645
    assert ids == set(rows) and len(ids) == 184
    a, b = [expert.Data(items, arm) for arm in expert.ARMS]
    diff = {k for k in a.cfg if a.cfg[k] != b.cfg[k]}
    assert diff == {"theta", "arm"}
    for n in range(1, 93):
        assert [dict(r, arm=b.arm) for r in a.batch(n)] == b.batch(n)
    return meta


def numeric():
    torch.manual_seed(41)
    z = torch.randn(7, 31, dtype=torch.float64, requires_grad=True)
    t = torch.randint(31, (7,))
    ce = torch.nn.functional.cross_entropy(z, t)
    assert torch.allclose(expert.token_losses(z, t, 0, 0.5).mean(), ce)
    p = z.softmax(-1)
    d = p.pow(-0.5)
    d = d / d.sum(-1, keepdim=True)
    target = 0.995 * one_hot(t, 31).double() + 0.005 * d
    want = -(target * p.log()).sum(-1)
    got = expert.token_losses(z, t, 0.005, 0.5)
    torch.testing.assert_close(got, want, atol=1e-13, rtol=1e-13)
    grad = torch.autograd.grad(got.sum(), z)[0]
    analytic = p - target + 0.0025 * d * (z - (z * d).sum(-1, keepdim=True))
    torch.testing.assert_close(grad, analytic, atol=1e-13, rtol=1e-13)
    assert (grad - (p - target)).abs().max() > 1e-5
    assert torch.autograd.gradcheck(
        lambda z: expert.token_losses(z, t, 0.005, 0.5).sum(), (z,)
    )
    assert torch.allclose(
        expert.token_losses(z, t, 0.005, 0).mean(),
        torch.nn.functional.cross_entropy(z, t, label_smoothing=0.005),
    )
    stress = torch.tensor([[-1e4, 0.0, 1e4]], dtype=torch.bfloat16, requires_grad=True)
    expert.token_losses(stress, t[:1] % 3, 0.005, 0.5).sum().backward()
    assert torch.isfinite(stress.grad).all()
    return float((grad - analytic).abs().max().detach())


def fixture(items):
    plan = copy.deepcopy(items[0])
    plan["config"]["logits_chunk"] = 3
    rows = {}
    for i, q in enumerate(sum(plan["batches"], [])):
        x = [3, 5, i % 31 + 1]
        y = [7, 12, 11, 6, 2][: 2 + i % 4]
        rows[q] = dict(qid=q, x=x, y=y, key=dig([q, x, y]), N=len(y))
    return (
        plan,
        rows,
        dict(
            order=dig(plan["batches"]),
            targets=dig(rows),
            tokens=sum(r["N"] for r in rows.values()),
        ),
    )


def dense(data, wide=False):
    # Separate full-sequence CE/ALS formulation. No use of the production hidden selector.
    net = kv_check.network()
    if wide:
        net.double()
    net.eval()
    batch = data.batch(1)
    row = batch[1]
    x, y = row["x"], row["y"]
    denom = sum(r["N"] for r in batch)
    v = expert.backward(net, row, data.spec, 2, denom)
    ps = tools.parameters(net)
    g = tools.flat([p.grad for p in ps])
    net.zero_grad(set_to_none=True)
    out = net(input_ids=torch.tensor([x + y]), use_cache=False).logits[0, :-1]
    labels = torch.tensor([-100] * (len(x) - 1) + y)
    keep = labels != -100
    prob = out[keep].double().softmax(-1)
    weights = prob.rsqrt()
    weights = weights / weights.sum(-1, keepdim=True)
    theta = data.spec["theta"]
    loss = (
        -(
            (
                (1 - theta) * one_hot(labels[keep], prob.shape[-1]).double()
                + theta * weights
            )
            * prob.log()
        ).sum()
        / denom
    )
    loss.backward()
    diff = (g - tools.flat([p.grad for p in ps])).abs().max().item()
    rel = float(
        torch.linalg.vector_norm(g - tools.flat([p.grad for p in ps]))
        / torch.linalg.vector_norm(g)
    )
    assert abs(v["loss"] - loss.item()) < 2e-6 and rel < 1e-6, (
        v,
        loss.item(),
        diff,
        rel,
    )
    if wide:
        assert diff < 1e-11
    return dict(max_abs=diff, relative=rel)


def run(data, folder, count, end=92, resume=False):
    net = kv_check.network()
    with train.Team(net, [str(i) for i in range(count)], None) as team:
        job = train.Job(data, team, folder, "fixture")
        job.execute(resume, end)
        assert job.state.updates == end
        if end == 92:
            # Exercise the actual PEFT save and reload functions with random miniature layers.
            expected = runtime.fingerprint(runtime.adapter(net))
            target = folder / (data.arm + "-export")
            runtime.save(net, target, expected)
            assert (
                runtime.fingerprint(runtime.load_file(str(target / runtime.WEIGHT)))
                == expected
            )
        return (
            job.state.version,
            tools.checksum(job.opt.state_dict()),
            tools.checksum(job.state.streams),
            [z["loss"] for z in job.state.history],
        )


def interface(items, source, adapter):
    # Read the released F0 adapter header only. Never give F0 an SFT identity.
    runtime.check_adapter(adapter, fixed=True)
    evaluation.handoff.check_adapter(adapter, fixed=True)
    pro = evaluation.bundle(source)
    assert pro["base_descriptor"] == evaluation.handoff.BASE
    seeds = set(read(source / "private/excluded-seeds.json"))
    for f in ["slots", "B0-slots", "replication-slots", "L1-slots"]:
        seeds.update(j["seed"] for j in read(source / ("input/" + f + ".json")))
    slots = evaluation.bare(source)
    assert {j["qid"] for j in slots} == set(items[1])
    assert (
        len({j["seed"] for j in slots}) == 2944
        and not {j["seed"] for j in slots} & seeds
    )
    for arm in expert.ARMS:
        for suite in ["bare", "level1"]:
            prompts, jobs, index = evaluation.requests(
                source, pro, arm, dig(arm), dig([arm]), suite
            )
            assert len(jobs) == len(index) == (1472 if suite == "bare" else 1480)
            assert len(prompts) == (184 if suite == "bare" else 660)
    return dict(fixed_header="F0", internal=1472, level1=1480, seed_collisions=0)


def regression(items, scratch):
    toy = fixture(items)
    res = {}
    for arm in expert.ARMS:
        data = expert.Data(toy, arm, synthetic=True)
        diff = [dense(data, True), dense(data)]
        ref = run(data, scratch / "one", 1)
        run(data, scratch / "two", 2, 17)
        reject(lambda: run(data, scratch / "two", 1, 18, True))
        restored = run(data, scratch / "two", 2, 92, True)
        assert restored == ref
        res[arm] = dict(
            max_grad_error=diff, final=ref[0], updates=len(ref[-1]), resume_after=17
        )
    assert res["SFT"]["final"] != res["ALS-SFT"]["final"]
    return res


if __name__ == "__main__":
    assert __debug__ and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    for k in ("data", "model", "references", "scratch", "eval", "adapter"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    assert not a.scratch.resolve().is_relative_to(expert.REPO)
    items = expert.examples(a.data.resolve(), a.model)
    out = dict(
        data=audit(items, a.references, a.model),
        analytic_max_error=numeric(),
        pin=expert.pin(),
    )
    out["evaluation"] = interface(items, a.eval, a.adapter)
    print(json.dumps(out), flush=True)
    with tempfile.TemporaryDirectory(dir=a.scratch) as d:
        out["training"] = regression(items, Path(d))
    print(json.dumps(dict(status="PASS", **out)), flush=True)
