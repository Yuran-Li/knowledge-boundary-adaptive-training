"""GPU-only production capacity gate. Called exclusively by authorized execution."""

import os, sys, tempfile, math, time, random, multiprocessing as mp
from pathlib import Path
from ..devices import envgpu, reserve
from ..common import write, digest, sha, lines, check, commit
from .core import cfg as settings, asset, recipe, tokenizer, prompt_pair, snapshot, G
from .monitor import Monitor

MODEL = os.environ["KBAT_1024_MODEL"]
GEMMA = MODEL == G
WINDOW = settings(MODEL)["train"]["context"]


def profile(worker):
    import torch, os

    runner = worker.model_runner
    kv = runner.kv_caches[0]
    block = worker.cache_config.block_size
    assert len(kv.shape) == 5 and 2 in tuple(kv.shape[:2])
    blocks = max(kv.shape[:2])
    sched = runner.scheduler_config
    with torch.inference_mode():
        h = runner._dummy_run(sched.max_num_batched_tokens)
        torch.cuda.synchronize()
        assert torch.isfinite(h).all()
    return dict(
        pid=os.getpid(),
        blocks=blocks,
        shape=list(kv.shape),
        block_size=block,
        kv_tokens=block * blocks,
        capacity=blocks // (((8620 if GEMMA else 8611) + block - 1) // block),
        window_capacity=blocks // ((WINDOW + block - 1) // block),
        max_seqs=sched.max_num_seqs,
        max_batch_tokens=sched.max_num_batched_tokens,
        allocated=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        finite=True,
    )


def mem(worker):
    import torch

    torch.cuda.synchronize()
    return [torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()]


def engine(pipe, card, path, fp, training=True):
    from src.kbat.engine import create
    from ..handoff import WEIGHT

    assert os.environ["CUDA_VISIBLE_DEVICES"] == card
    window = WINDOW if training else settings(MODEL)["eval"]["engine"]["maxlen"]
    llm, _, Request = create(snapshot(MODEL), window, training=training, gemma=GEMMA)
    eng = llm.llm_engine
    assert not eng.has_unfinished_requests()
    data = eng.collective_rpc(profile)[0]
    if GEMMA:
        from .alignment import verify

        data["parity"] = verify(eng, Request, path, fp)
    else:
        for n in (1, 2):
            assert sha(path / WEIGHT) == fp
            eng.add_lora(Request(str(n), n, str(path)))
            assert set(eng.list_loras()) == {n}
    assert not eng.has_unfinished_requests()
    al, rs = eng.collective_rpc(mem)[0]
    data.update(
        role="sampler",
        device=card,
        allocated=max(al, data["allocated"]),
        reserved=max(rs, data["reserved"]),
        adapter_sha=fp,
        sync=[1, 2, 3] if GEMMA else [1, 2],
        requests=0,
    )
    assert data["max_seqs"] == (
        int(os.environ["KBAT_WAVE"]) if training or GEMMA else 32
    )
    assert data["kv_tokens"] >= window
    data.update(
        window=window,
        training=training,
        dispatch=32,
        waves=math.ceil(32 / min(data["max_seqs"], data["window_capacity"])),
    )
    if training:
        assert (
            data["window_capacity"] >= data["max_seqs"]
        ), "KV capacity needs smaller wave"
    pipe.send(data)
    assert pipe.recv() == "release"


def exercise(ids, temp):
    from . import runtime as rt
    from .routing import jobs
    from .loader import dataset
    import torch

    os.environ.update(envgpu(ids[0]))
    cfg = recipe(MODEL, "m1")[0]
    if GEMMA:
        x = [2] + [42] * 427
        h = [2] + [43] * 4602
    else:
        rows = {r["id"]: r for r in dataset(cfg)[0]}
        ev = list(lines(asset(MODEL + "/evidence.jsonl")))
        tok = tokenizer(MODEL)

        def extreme(field):
            return prompt_pair(
                tok, MODEL, cfg, rows[max(ev, key=lambda r: r[field])["id"]]
            )

        x, h = extreme("prompt")[0], extreme("teacher")[1]
        assert len(x) == 419 and len(h) == 4598
    torch.set_num_threads(1)
    net, ps, _, _ = rt.setup()
    torch.cuda.manual_seed(42)
    fp = rt.fingerprint(rt.adapter(net))
    assert fp == cfg["initial"]
    path = temp / "adapter"
    sh = rt.save(net, path, fp)
    frozen = [(p, p._version) for p in net.parameters() if not p.requires_grad]
    gs = torch.cuda.get_rng_state()
    cs = torch.get_rng_state()
    py = random.getstate()
    if GEMMA:
        from .alignment import train_probe

        write(temp / "alignment.json", train_probe(net, temp / "perturb", rt))
    assert fp == rt.fingerprint(rt.adapter(net))
    ctx = mp.get_context("spawn")
    workers = []
    fleet = None
    table = {}
    tests = []
    try:
        for d in ids[4:]:
            os.environ.update(envgpu(d))
            a, b = ctx.Pipe()
            p = ctx.Process(target=engine, args=(b, d, path, sh))
            p.start()
            b.close()
            workers.append((p, a, d))
        os.environ.update(envgpu(ids[0]))
        fleet = rt.Fleet(ids[:4], True, ps)
        # FP32 Adam moments, pre-step snapshot and an additional equal-size workspace.
        n = sum(p.numel() for p in ps)
        buffers = torch.zeros((4, n), device="cuda", dtype=torch.float32)
        for p, conn, d in workers:
            assert conn.poll(900), (d, p.exitcode)
            table[d] = conn.recv()
            print("ENGINE", table[d], flush=True)
        full = [42, 303, 287, 198, 27, 15, 365, 1201] * 1024
        full[-1] = 106 if GEMMA else 151645
        for i, ks in enumerate(
            ([0, 0, 4, 1] + [8] * 12, [0, 3, 0, 8, 6] + [8] * 11, [8] * 16), 1
        ):
            ys = [full if i == 1 else full[:63] + [full[-1]]] * 128
            r = [int(j < k) for k in ks for j in range(8)]
            if i == 1:
                r[23] = "U"
            if i == 2:
                r[13:16] = ["U"] * 3
            batch = jobs(cfg, [(x, h)] * 16, ys, r)
            batch = [
                (j, u, v, y, "forward" if j // 8 in (1, 2) and w == 1.0 else w)
                for j, u, v, y, w in batch
            ]
            start = time.time()
            losses, shards = fleet.run(net, fp, i, batch)
            assert len(losses) == len(batch) and all(math.isfinite(v) for v in losses)
            norm = (
                torch.nn.utils.clip_grad_norm_(ps, 0.1, error_if_nonfinite=True).item()
                if batch
                else 0.0
            )
            assert norm > 0 if batch else all(p.grad is None for p in ps)
            counts = [len(z["members"]) for z in shards]
            from .routing import divisors

            assert {
                m["j"]: m["divisor"] for z in shards for m in z["members"]
            } == divisors(batch)
            assert counts == [[8, 8, 7, 8], [16, 5, 8, 0], [0] * 4][i - 1]
            for rank, l in enumerate(shards):
                d = l["device"]
                v = table.setdefault(
                    d,
                    dict(
                        device=d,
                        pid=l["pid"],
                        role="train",
                        allocated=0,
                        reserved=0,
                        finite=True,
                    ),
                )
                v.update(
                    allocated=max(
                        v["allocated"], l.get("peak", torch.cuda.max_memory_allocated())
                    ),
                    reserved=max(
                        v["reserved"],
                        l.get("reserved", torch.cuda.max_memory_reserved()),
                    ),
                )
            tests.append(
                dict(
                    iteration=i,
                    seconds=time.time() - start,
                    shards=shards,
                    counts=counts,
                    norm=norm,
                    denom=len(batch),
                )
            )
            print("TRAIN", i, counts, norm, table[ids[0]], flush=True)
        assert all(p._version == ver and p.grad is None for p, ver in frozen)
        assert rt.fingerprint(rt.adapter(net)) == fp
        net.zero_grad(set_to_none=True)
        assert all(p.grad is None for p in ps)
        del buffers
        torch.cuda.set_rng_state(gs)
        torch.set_rng_state(cs)
        random.setstate(py)
        assert (
            torch.equal(gs, torch.cuda.get_rng_state())
            and torch.equal(cs, torch.get_rng_state())
            and random.getstate() == py
        )
        return dict(
            table=table,
            tests=tests,
            teacher=len(h) + 8192,
            student=len(x) + 8192,
            initial=fp,
            restored=True,
            rng=digest(gs.numpy().tobytes()),
            adapter_sha=sh,
            adam_and_workspace_bytes=16 * n,
        )
    finally:
        for p, c, d in workers:
            try:
                c.send("release")
            except (EOFError, BrokenPipeError):
                pass
        if fleet is not None:
            fleet.close()
        for p, c, d in workers:
            p.join(120)
            c.close()
            if p.is_alive():
                p.terminate()
                p.join()
            if p.exitcode and sys.exc_info()[0] is None:
                raise RuntimeError(("sampler exit", d, p.exitcode))
        torch.cuda.empty_cache()


def gate(folder, signature):
    folder.mkdir(exist_ok=True, parents=True)
    devices = os.environ["CUDA_VISIBLE_DEVICES"]
    try:
        with reserve(8) as ids, Monitor(
            "preflight", folder, ids
        ) as mon, tempfile.TemporaryDirectory(dir=folder) as tmp:
            result = exercise(ids, Path(tmp))
            path = Path(tmp) / "adapter"
            ctx = mp.get_context("spawn")
            os.environ.update(envgpu(ids[-1]))
            control, peer = ctx.Pipe()
            proc = ctx.Process(
                target=engine, args=(peer, ids[-1], path, result["adapter_sha"], False)
            )
            proc.start()
            peer.close()
            try:
                check(control.poll(900), "external engine timeout")
                result["external_engine"] = control.recv()
                control.send("release")
            finally:
                proc.join(120)
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            check(
                proc.exitcode == 0 and result["external_engine"]["finite"],
                "external engine",
            )
        check(
            set(mon.data) == set(result["table"])
            and all(d["min_free"] >= 4096 * 1024**2 for d in mon.data.values()),
            "memory headroom",
        )
        write(
            folder / f"preflight-{time.time_ns()}.json",
            dict(
                status="PASS",
                driver=mon.data,
                signature=signature,
                commit=commit(),
                model=MODEL,
                **result,
            ),
            True,
        )
    finally:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices
