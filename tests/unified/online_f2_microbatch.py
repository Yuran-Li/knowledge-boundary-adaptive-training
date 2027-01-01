"""Isolate batch shape for two actual slots. Keep the original per-slot dropout RNG states."""

import argparse
import os
import sys
import time
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.kbat import grpo
from src.kbat.baseline import core
from src.kbat.baseline.loss import bounded_kl, frozen_teacher, update_question
from src.kbat.common import digest, sha, write
from src.kbat.objectives import aligned
from src.kbat.online_f2.batch_replay import Archive
from src.kbat.online_f2.diagnostic_device import diagnostic_device
from src.kbat.online_f2.loss import forward_slot


def remember(states, module, args):
    if module.training:
        x = args[0]
        state = torch.cuda.get_rng_state() if x.is_cuda else torch.get_rng_state()
        if module not in states:
            states[module] = (state, x.shape)
        prior, shape = states[module]
        assert x.shape == shape and torch.equal(prior, state)


def replay(rows, module, x):
    assert module.training and len(rows) == len(x)
    result = []
    for item, record in zip(x.split(1), rows, strict=True):
        state, shape = record[module]
        assert item.shape == shape
        if x.is_cuda:
            torch.cuda.set_rng_state(state)
        else:
            torch.set_rng_state(state)
        result.append(F.dropout(item, p=module.p, training=True))
    return torch.cat(result, dim=0)


def unit():
    torch.manual_seed(42)
    z = torch.nn.Dropout(0.05)
    data = torch.randn(2, 64, 256)
    states = [{}, {}]
    values = []
    for item, record in zip(data.split(1), states, strict=True):
        with z.register_forward_pre_hook(partial(remember, record)):
            values.append(z(item))
    after = torch.get_rng_state()
    assert torch.equal(replay(states, z, data), torch.cat(values)) and torch.equal(
        after, torch.get_rng_state()
    )
    print("PASS serial and paired dropout masks")


def check_pair(net, params, route, opts, stops, streams, mixed):
    first = next(
        j // 8 for j, x, h, y, w in route.jobs if isinstance(w, tuple) == mixed
    )
    jobs = [row for row in route.jobs if row[0] // 8 == first][:2]
    assert len(jobs) == 2 and jobs[0][1] == jobs[1][1]
    modules = [
        m
        for name, m in net.named_modules()
        if "lora_dropout." in name and isinstance(m, torch.nn.Dropout)
    ]
    assert len(modules) == 252
    torch.cuda.set_rng_state(streams[first % 4])
    states = [{}, {}]
    refs = []
    xs = []
    ys = []
    divisors = []
    values = []
    net.zero_grad(set_to_none=True)
    for (j, x, h, y, w), record in zip(jobs, states, strict=True):
        y = y[:64]
        assert len(y) == 64
        h = x if mixed else opts[j]["adaptive_f2"]
        d = route.denominators[j]
        refs.append(frozen_teacher(net, h, y))
        xs.append(x)
        ys.append(y)
        divisors.append(d)
        with ExitStack() as stack:
            for mod in modules:
                stack.enter_context(
                    mod.register_forward_pre_hook(partial(remember, record))
                )
            if mixed:
                loss = update_question(
                    net, x, h, y, True, d, w, diagnostics={}, stops=stops
                )
            else:
                loss = forward_slot(
                    net, x, h, y, d, dict(online_forward=1.0), {}, stops
                )
        assert len(record) == len(modules)
        values.append(loss / d)
    final_state = torch.cuda.get_rng_state()

    def flat():
        return torch.cat([p.grad.detach().flatten() for p in params]).double()

    ref = flat()
    net.zero_grad(set_to_none=True)
    with torch.random.fork_rng(devices=[0]), ExitStack() as stack:
        for mod in modules:
            stack.enter_context(
                patch.object(mod, "forward", partial(replay, states, mod))
            )
        net.train()
        ids = torch.tensor([x + y for x, y in zip(xs, ys, strict=True)], device="cuda")
        out = (
            net.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state
        )
        head = net.get_output_embeddings()
        terms = []
        for i, (_, x, _, _, w) in enumerate(jobs):
            student = head(aligned(out[i], len(x), 64))
            with torch.no_grad():
                teacher = head(refs[i])
            if mixed:
                idx = torch.tensor(ys[i], device="cuda")[:, None]

                def lp(z):
                    return z.float().log_softmax(-1).gather(1, idx).flatten()

                actual = lp(student)
                terms.append(
                    grpo.policy(
                        grpo.STANDARD, actual, actual.detach(), lp(teacher), w[1]
                    )[0].mean()
                    / divisors[i]
                )
            else:
                terms.append(
                    bounded_kl(student, teacher, True, k=128, cap=None).mean()
                    / divisors[i]
                )
        joint = sum(terms)
        joint.backward()
    assert torch.equal(torch.cuda.get_rng_state(), final_state)
    got = flat()
    assert (
        torch.isfinite(got).all()
        and torch.isfinite(ref).all()
        and torch.isfinite(joint)
    )
    net.zero_grad(set_to_none=True)
    return dict(
        slots=[r[0] for r in jobs],
        positions=128,
        dropout_modules=len(modules),
        serial=sum(values),
        paired=float(joint.detach()),
        cos=float((ref @ got) / ref.norm() / got.norm()),
        relative=float((got - ref).norm() / ref.norm()),
        restored=True,
    )


def main(a):
    assert __debug__
    if not a.approved_no_update:
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        return unit()
    from peft import set_peft_model_state_dict

    arc = Archive(a.root, a.out)
    row = arc.selection["primary"][0]
    target = a.out / "microbatch.json"
    assert not target.exists() and sha(arc.checkpoint(row)) == row["prev"]
    score, route, opts = arc.batch(row)
    ck = torch.load(
        arc.checkpoint(row), weights_only=True, mmap=True, map_location="cpu"
    )
    streams = [ck["gpu"]] + [
        torch.tensor(list(x["gpu"]), dtype=torch.uint8) for x in ck["ranks"]
    ]
    os.environ["KBAT_1024_MODEL"] = core.Q
    with diagnostic_device(a.shared_lease):
        from src.kbat.baseline import runtime

        start = time.monotonic()
        net, ps, _, _ = runtime.setup()
        set_peft_model_state_dict(net, ck["adapter"])
        assert (
            runtime.fingerprint(runtime.adapter(net))
            == score["version"]
            == ck["version"]
        )
        pairs = {
            k: check_pair(net, ps, route, opts, runtime.STOPS, streams, k == "G")
            for k in ("G", "D")
        }
        assert runtime.fingerprint(runtime.adapter(net)) == score["version"]
        rec = dict(
            step=row["step"],
            pairs=pairs,
            updates=0,
            batch=digest(score),
            peak=torch.cuda.max_memory_allocated(),
            seconds=time.monotonic() - start,
            device=os.environ["CUDA_VISIBLE_DEVICES"],
        )
        write(target, rec, exclusive=True)
        print(rec)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ("root", "out", "shared-lease"):
        p.add_argument("--" + n, type=Path)
    p.add_argument("--approved-no-update", action="store_true")
    main(p.parse_args())
