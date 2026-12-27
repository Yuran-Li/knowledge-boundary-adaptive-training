"""Deterministic pre-sampler parity check. No generated tokens or optimizer."""


def train_probe(net, path, rt):
    import torch

    ids = [2] + [256 + (j * j * 19 + 401 * j) % 30000 for j in range(1100)]
    u = torch.tensor([ids], device="cuda")

    def logits():
        h = (
            net.get_base_model()
            .model(input_ids=u, use_cache=False)
            .last_hidden_state[0, -1]
        )
        return net.get_output_embeddings()(h[None])[0].float().log_softmax(0)

    with torch.no_grad():
        net.eval()
        with net.disable_adapter():
            base = logits()
        zero = logits()
        assert torch.equal(base, zero) and len(base) == 262208
        params = [
            p
            for n, p in net.named_parameters()
            if ".down_proj.lora_B." in n
            and int(n.split("layers.")[1].split(".")[0]) >= 26
        ]
        assert len(params) == 8 and all(not p.count_nonzero() for p in params)
        gen = torch.Generator(device="cuda").manual_seed(118)
        for p in params:
            p.normal_(std=0.22, generator=gen)
        changed = logits()
        with net.disable_adapter():
            assert torch.equal(base, logits())
        fp = rt.fingerprint(rt.adapter(net))
        sha = rt.save(net, path, fp)
        for p in params:
            p.zero_()
        assert torch.equal(zero, logits())
        idx = torch.unique(torch.cat([v.topk(128).indices for v in (base, changed)]))
        assert (
            torch.isfinite(changed).all()
            and torch.mean((base[idx] - changed[idx]) ** 2) > 0.01
        )
        return dict(
            ids=ids,
            columns=idx.tolist(),
            zero=zero[idx].tolist(),
            changed=changed[idx].tolist(),
            temporary_sha=sha,
            temporary_fp=fp,
        )


def probe(worker, ids, columns, request, uid, last):
    from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
    from vllm import SamplingParams
    import math, torch
    from vllm.lora.request import LoRARequest

    if request is not None:
        request = LoRARequest(*request)
    r = worker.model_runner
    new = NewRequestData(
        uid,
        ids,
        None,
        [],
        [],
        [],
        SamplingParams(max_tokens=1, seed=42),
        list(range(math.ceil(len(ids) / worker.cache_config.block_size))),
        0,
        request,
    )
    s = SchedulerOutput(
        [new],
        [],
        {uid: len(ids)},
        len(ids),
        {},
        {},
        0,
        {last} if last else set(),
        [],
        {},
        None,
    )

    class Captured(Exception):
        pass

    old = r.model.compute_logits
    out = []

    def tap(*args, **kwargs):
        v = old(*args, **kwargs)[-1].float()
        assert len(v) >= 262208 and torch.isfinite(v[:262208]).all()
        out.extend(v[:262208].log_softmax(0)[columns].tolist())
        raise Captured()

    r.model.compute_logits = tap
    try:
        with torch.inference_mode():
            r.execute_model(s)
    except Captured:
        pass
    finally:
        r.model.compute_logits = old
    assert len(out) == len(columns)
    return out


def verify(eng, Request, path, fp):
    import numpy as np
    from ..common import read, sha, digest
    from src.kbat.handoff import WEIGHT

    t = read(path.parent / "alignment.json")
    vals = []
    last = None
    for n in range(5):
        req = None
        if n in (1, 2, 3):
            p = path if n != 2 else path.parent / "perturb"
            assert sha(p / WEIGHT) == (fp if n != 2 else t["temporary_sha"])
            req = Request(str(n), n, str(p))
            eng.add_lora(req)
            assert set(eng.list_loras()) == {n}
        uid = "probe" + str(n)
        vals.append(
            np.array(
                eng.collective_rpc(
                    probe,
                    args=(
                        t["ids"],
                        t["columns"],
                        [str(n), n, str(p)] if req is not None else None,
                        uid,
                        last,
                    ),
                )[0]
            )
        )
        last = uid
    # Feed a full fixed tensor to the prefill/KV path without entering sampling.
    long = ([2] + [303, 287, 198, 27, 15, 365, 1201] * 2400)[:16384]
    eng.collective_rpc(probe, args=(long, [42], ["3", 3, str(path)], "long", last))
    b, z, c, restored, off = vals
    rms = lambda x: float(np.sqrt(np.mean(x * x)))
    x = np.array(t["changed"]) - t["zero"]
    y = c - z
    v = dict(
        zero_rmse=rms(z - t["zero"]),
        changed_rmse=rms(c - t["changed"]),
        zero_effect=rms(z - b),
        restore=rms(restored - z),
        disabled=rms(off - b),
        delta=rms(y),
        cosine=float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)),
        probe=digest(t),
        columns=len(x),
        long=len(long),
    )
    assert (
        max(v["zero_rmse"], v["changed_rmse"]) <= 0.75
        and max(v["zero_effect"], v["restore"], v["disabled"]) <= 0.02
        and v["delta"] > 0.1
        and v["cosine"] > 0.65
    ), v
    return v
