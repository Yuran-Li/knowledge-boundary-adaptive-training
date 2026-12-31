"""Spawned per-device processes. Only the coordinator updates AdamW or advances the cursor."""

from . import telemetry as tm

import os, sys, importlib, multiprocessing as mp
from types import SimpleNamespace as Bundle
import torch
from ..common import check, digest, sha, write
from ..devices import envgpu
from ..handoff import WEIGHT
from ..science import operators as objective


def calculate(ctx, part, state):
    torch.cuda.set_rng_state(state)
    if tm._folder:
        installed = torch.cuda.get_rng_state()
        check(torch.equal(installed, state), "rank RNG installation")
        tm.event("rank_rng", installed=digest(bytes(installed)))
    before = torch.get_rng_state()
    with tm.span("rank_compute", tokens=sum(len(v[3]) for v in part)), tm.forwards(
        ctx, part
    ):
        rows = objective.strategy(ctx.recipe).calculate(ctx, part)
    after = torch.cuda.get_rng_state()
    check(
        torch.equal(before, torch.get_rng_state())
        and torch.equal(after, state) != bool(part),
        "rank dropout RNG",
    )
    check(
        all(p.grad is None for p in ctx.net.parameters() if not p.requires_grad),
        "frozen backbone",
    )
    return rows, bytes(after)


def train_rank(pipe, rank, recipe, cfg, buffer, stops, shared=False):
    from ..baseline import runtime

    net, ps, _, _ = tm.call("model_load", runtime.setup)
    check(runtime.fingerprint(runtime.adapter(net)) == cfg["initial"], "helper model")
    if shared:
        from .residency import release

        release(net)
    torch.cuda.manual_seed(42 + rank)
    pipe.send(("ready", os.getpid(), bytes(torch.cuda.get_rng_state())))
    ctx = Bundle(
        net=net, ps=ps, recipe=recipe, cfg=cfg, stops=stops, grads=buffer[:128]
    )
    while (msg := pipe.recv()) is not None:
        step, version, part, denom, lp, prior, stream = msg
        tm.step(step)
        with tm.span("student_install"):
            objective.install(ps, buffer[128])
            check(
                objective.fingerprint(objective.flat(ps)) == version,
                "student broadcast",
            )
        ctx.state = Bundle(
            ema=buffer[129].to("cuda") if objective.strategy(recipe).ema else None,
            history=[dict(D=prior)],
        )
        ctx.route = Bundle(denominators=denom)
        ctx.lp = lp
        rows, new = calculate(ctx, part, torch.tensor(list(stream), dtype=torch.uint8))
        if shared:
            ctx.state = None
            tm.call("train_release", release, net)
        pipe.send((step, version, rows, new))
        gate = pipe.recv()
        if gate is None:
            return
        check(gate[:2] == (step, version) and len(gate[2]) == 64, "gate")
        pipe.send(gate)


def sample(llm, Params, req, path, step, fp, items, sd):
    params = [
        Params(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=x.seed,
            max_tokens=8192,
            **({"logprobs": 0} if sd else {}),
        )
        for j, x in items
    ]
    outputs = llm.generate(
        [{"prompt_token_ids": x.prompt} for j, x in items],
        params,
        lora_request=req,
        use_tqdm=False,
    )
    check(
        set(llm.llm_engine.list_loras()) == {step} and sha(path / WEIGHT) == fp,
        "loaded version",
    )
    for (j, x), out in zip(items, outputs, strict=True):
        check(
            list(out.prompt_token_ids) == x.prompt and len(out.outputs) == 1, "prompt"
        )
        y = out.outputs[0]
        r = dict(
            key=x.key,
            token_ids=list(y.token_ids),
            finish=y.finish_reason,
            stop_reason=y.stop_reason,
            seed=x.seed,
            prompt_sha=digest(x.prompt),
            cap=8192,
            adapter_sha=fp,
            lora_id=step,
            device=os.environ["CUDA_VISIBLE_DEVICES"],
            pid=os.getpid(),
        )
        if sd:
            lp = [
                float(l[t].logprob)
                for l, t in zip(y.logprobs, y.token_ids, strict=True)
            ]
            write(
                path / (x.key + ".lp"),
                dict(
                    key=x.key,
                    ids=digest(r["token_ids"]),
                    prompt=r["prompt_sha"],
                    adapter=fp,
                    source="vllm_v1_raw",
                    lp=lp,
                ),
                True,
            )
        write(path / (x.key + ".json"), dict(record=r, sha=digest(r)), True)


def rollout_rank(pipe, model, raw, shared=False):
    if shared:
        from .residency import Cache, create
    else:
        from ..engine import create

    module = None

    if raw:
        os.environ["VLLM_USE_V1"] = "1"
        sys.path.insert(0, str(raw.parent))
        module = importlib.import_module("rawprob")
        check(
            module.__file__ == str(raw)
            and sha(raw)
            == "733af9a288d2977ff6b5c98babdef6f92736889c54e33c2b8ac7301c38d26b59",
            "prefill source",
        )
    llm, Params, Request = tm.call("vllm_init", create, model, 10240, training=True)
    eng = llm.llm_engine
    cache = Cache(eng) if shared else None
    try:
        serve(pipe, llm, Params, Request, module, cache)
    finally:
        if cache and not cache.awake:
            cache.switch("wake")


def serve(pipe, llm, Params, Request, module, cache):
    eng = llm.llm_engine
    pipe.send(("ready", os.getpid()))
    loaded = (0, None)
    while (msg := pipe.recv()) is not None:
        op, step, fp, path, data = msg
        tm.step(step)
        if op in ("sleep", "wake"):
            check(cache and loaded == (step, fp), "stale phase transition")
            cache.switch(op)
            pipe.send((op, step, fp, os.getpid(), None))
            continue
        check(cache is None or cache.awake, "KV pool unavailable")
        check(
            sha(path / WEIGHT) == fp and not eng.has_unfinished_requests(),
            "busy or wrong sampler",
        )
        req = Request(str(step), step, str(path))
        if op == "sync":
            if cache:
                check(loaded[0] == 0 or step == loaded[0] + 1, "adapter generation")
            tm.call("add_lora", eng.add_lora, req)
            loaded = (step, fp)
        else:
            check(loaded == (step, fp), "stale sampler")
        check(set(eng.list_loras()) == {step}, "LoRA")
        if op == "sync":
            tm.event("adapter_ready", adapter=fp, generation=step)
        result = None
        if op == "generate":
            with tm.span("rollout_rank", requests=len(data)):
                sample(llm, Params, req, path, step, fp, data, bool(module))
        elif op == "prefill":
            check(module and step == 1, "prefill scope")
            with tm.span("prefill", requests=len(data)):
                result = eng.collective_rpc(module.prefill, args=(req, data))[0]
        else:
            check(op == "sync", "unknown operation")
        pipe.send((op, step, fp, os.getpid(), result))


def launch_worker(folder, fn, *args):
    tm.enable(folder)
    fn(*args)


class Child:
    def __init__(self, card, fn, *args):
        ctx = mp.get_context("spawn")
        self.pipe, end = ctx.Pipe()
        self.proc = ctx.Process(target=launch_worker, args=(tm._folder, fn, end, *args))
        os.environ.update(envgpu(card))
        self.proc.start()
        end.close()

    def receive(self):
        check(self.pipe.poll(3600), "rank timeout")
        return self.pipe.recv()

    def ready(self):
        r = self.receive()
        check(r[:2] == ("ready", self.proc.pid), "rank initialization")
        return r[2:]

    def result(self, op, step, fp):
        r = self.receive()
        check(r[:4] == (op, step, fp, self.proc.pid), "rank response")
        return r[4]


def shutdown(children, *, stop=None):
    failed = []
    for c in children:
        try:
            c.pipe.send(stop)
        except (BrokenPipeError, EOFError, ConnectionError):
            pass
        c.pipe.close()
    for c in children:
        p = c.proc
        p.join(30)
        if p.is_alive():
            p.terminate()
            p.join(10)
        if p.is_alive():
            p.kill()
            p.join()
        if p.exitcode:
            failed.append((p.pid, p.exitcode))
    if not sys.exc_info()[0]:
        check(not failed, "rank exit " + str(failed))
