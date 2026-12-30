"""Opt-in GPU benchmark with no production ledger, checkpoint or publication.

Run with the frozen Qwen environment, KBAT_DATA_ROOT, assigned devices and
an existing M1 store. Example: python -IB tests/unified/hybrid_probe.py h1
/absolute/reference/train /absolute/new-scratch. Select h0 for sleep only,
h1 for h0 and a synthetic 256-token optimizer probe on the same engine, or
h2 for two online M1 batches on eight devices after both single-GPU checks.
Use a fresh scratch path each time. The first four logical streams come from
the reference. Extra streams change dropout mapping. Never resume this probe.
"""

import argparse
import functools
import json
import os
import sys
from pathlib import Path
from time import perf_counter as clock
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.kbat import devices, engine
from src.kbat.baseline import core
from src.kbat.common import ROOT, check, digest, sha
from src.kbat.handoff import WEIGHT

if __name__ == "__mp_main__" and os.environ.get("KBAT_ENGINE_CHILD") == "1":
    engine.compatibility()


def observe(worker, awake):
    """Inspect the actual V1 worker. Only sample mapped model memory."""
    import os
    import time
    import torch
    from vllm.compilation.counter import compilation_counter
    from vllm.device_allocator import cumem

    torch.cuda.synchronize()
    alloc = cumem.CuMemAllocator.get_instance()
    pools = {}
    for data in alloc.pointer_to_data.values():
        pools[data.tag] = pools.get(data.tag, 0) + data.handle[1]
    if not hasattr(worker, "release_seconds"):
        worker.release_seconds = {}
        release = cumem.unmap_and_release

        def timed(handle):
            tag = alloc.pointer_to_data[handle[2]].tag
            t = time.perf_counter()
            release(handle)
            times = worker.release_seconds
            times[tag] = times.get(tag, 0.0) + time.perf_counter() - t

        cumem.unmap_and_release = timed
    free, total = torch.cuda.mem_get_info()
    model = worker.model_runner.model
    p = next(model.parameters())
    return dict(
        pid=os.getpid(),
        model=id(model),
        ptr=p.data_ptr(),
        pools=pools,
        graphs=compilation_counter.num_cudagraph_caputured,
        sample=p.detach().flatten()[:8].float().tolist() if awake else None,
        used=total - free,
        released=dict(worker.release_seconds),
    )


def synchronize(worker):
    import torch

    torch.cuda.synchronize()


class Sampler:
    def __init__(self, record):
        engine.compatibility()
        import vllm

        check(vllm.__version__ == "0.8.4", "probe instrumentation requires 0.8.4")
        t = clock()
        # Keep the locked factory and its sampling limits intact.
        with patch.object(
            vllm, "LLM", functools.partial(vllm.LLM, enable_sleep_mode=True)
        ):
            self.llm, self.params, self.request = engine.create(
                core.snapshot(core.Q), 10240, training=True
            )
        self.eng = self.llm.llm_engine
        self.sync()
        record["init"] = clock() - t
        self.base = self.state()
        record["base"] = self.base
        check(self.base["graphs"] > 0 and self.base["pools"]["kv_cache"], "capture")

    def sync(self):
        self.eng.collective_rpc(synchronize)

    def state(self, awake=True):
        return self.eng.collective_rpc(observe, args=(awake,))[0]

    def load(self, path, version, expected):
        t = clock()
        check(sha(path / WEIGHT) == expected, "adapter file")
        self.req = self.request(str(version), version, str(path))
        self.eng.add_lora(self.req)
        check(set(self.eng.list_loras()) == {version}, "adapter version")
        self.sync()
        return clock() - t

    def probe(self):
        p = self.params(temperature=0, max_tokens=12, logprobs=5, seed=42)
        output = self.llm.generate(
            [{"prompt_token_ids": [42, 43, 44, 45]}],
            p,
            lora_request=self.req,
            use_tqdm=False,
        )[0].outputs[0]
        self.sync()
        check(output.token_ids and output.logprobs, "empty probe")
        return digest(
            [
                list(output.token_ids),
                [
                    sorted((k, v.logprob) for k, v in row.items())
                    for row in output.logprobs
                ],
            ]
        )

    def sleep(self, row):
        check(not self.eng.has_unfinished_requests(), "inflight generation")
        self.sync()
        t = clock()
        self.llm.sleep(level=1)
        self.sync()
        row["sleep"] = clock() - t
        row["asleep"] = self.state(False)

    def wake(self, row):
        for tag in ("weights", "kv_cache"):
            t = clock()
            self.llm.wake_up(tags=[tag])
            self.sync()
            row[tag] = clock() - t
            row[tag + "_used"] = self.state(False)["used"]

    def verify(self, row):
        state = row["restored"] = self.state()
        for key in ("pid", "ptr", "model", "graphs", "sample", "pools"):
            check(state[key] == self.base[key], "restore: " + key)
        check(set(self.eng.list_loras()) == {self.req.lora_int_id}, "lost adapter")


def log(folder, rank, data):
    with (folder / f"rank-{rank}.jsonl").open("a") as f:
        print(json.dumps(dict(at=clock(), **data), allow_nan=False), file=f)


def primitive(args):
    path = args.reference / "online/step-002"
    init = {}
    sampler = Sampler(init)
    init["load"] = sampler.load(path, 2, sha(path / WEIGHT))
    init["probe"] = sampler.probe()
    log(args.output, 0, init)
    for i in range(3):
        row = dict(cycle=i)
        sampler.sleep(row)
        sampler.wake(row)
        row["probe"] = sampler.probe()
        sampler.verify(row)
        log(args.output, 0, row)
        check(row["probe"] == init["probe"], "probe changed across sleep")
    if args.stage == "h1":
        share(args, sampler, init["probe"], path)


def share(args, sampler, before, path):
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from src.kbat.baseline import runtime
    from src.kbat.unified.device import Device
    from research.scientific_config import resolve

    row = dict(cycle="h1")
    sampler.sleep(row)
    cfg = resolve("m1", platform="vast")[1]["recipe"]
    t = clock()
    net, ps, _, _ = runtime.setup()
    weights = load_file(str(path / WEIGHT))
    set_peft_model_state_dict(net, weights)
    check(
        runtime.fingerprint(runtime.adapter(net)) == runtime.fingerprint(weights),
        "student",
    )
    opt = Device.optimizer(None, ps, cfg)
    torch.cuda.synchronize()
    row["setup"] = clock() - t
    net.train()
    x = torch.arange(256, device="cuda").view(1, -1)
    t = clock()
    loss = net(x, labels=x, use_cache=False).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(ps, cfg["clip_norm"], error_if_nonfinite=True)
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    row.update(
        update=clock() - t, loss=loss.item(), peak=torch.cuda.max_memory_reserved()
    )
    new = args.output / "adapter"
    t = clock()
    fp = runtime.save(net, new, runtime.fingerprint(runtime.adapter(net)))
    row["save"] = clock() - t
    t = clock()
    net.cpu()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    row["offload"] = clock() - t
    sampler.wake(row)
    row["load"] = sampler.load(new, 3, fp)
    row["probe"] = sampler.probe()
    sampler.verify(row)
    log(args.output, 0, row)
    check(row["probe"] != before, "unchanged output")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["h0", "h1", "h2"])
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    check(
        __debug__
        and args.reference.is_absolute()
        and args.reference.is_dir()
        and args.output.is_absolute()
        and args.output.resolve() == args.output
        and not args.output.is_relative_to(args.reference.resolve())
        and not args.output.is_relative_to(ROOT)
        and not args.output.is_relative_to(core.private()),
        "paths",
    )
    check(os.environ.get("KBAT_DATA_ROOT"), "explicit data root required")
    args.output.mkdir(mode=0o700)
    os.environ.update(
        KBAT_1024_MODEL=core.Q,
        KBAT_DEVICE_LOCKS=str(core.private() / "runs/locks"),
        KBAT_WAVE="16",
        KBAT_CHUNK=str(core.cfg(core.Q)["effective_chunk"]),
        TOKENIZERS_PARALLELISM="false",
        VLLM_USE_V1="1",
    )
    core.snapshot(core.Q)
    from src.kbat.unified import telemetry as tm

    tm.enable(args.output / "telemetry")
    with devices.reserve(8 if args.stage == "h2" else 1) as ids, tm.monitor(ids):
        if args.stage == "h2":
            joint(args, ids)
        else:
            os.environ.update(devices.envgpu(ids[0]))
            primitive(args)


def weighted_parts(route, recipe, width):
    from src.kbat.unified.balance import estimates

    # Cost is computed only over selected answers. Keep whole G8 groups.
    answers = [[] for _ in range(128)]
    groups = {}
    for j, _, _, y, _ in route.jobs:
        answers[j] = y
        groups.setdefault(j // 8, None)
    costs = estimates(route.jobs, answers, recipe)["weighted"]
    loads = [0] * width
    for q in sorted(groups, key=lambda k: (-costs[k], k)):
        r = min(range(width), key=loads.__getitem__)
        groups[q] = r
        loads[r] += costs[q]
    return [
        [job for job in route.jobs if groups[job[0] // 8] == r] for r in range(width)
    ]


def move(net, ps, device):
    import torch

    net.zero_grad(set_to_none=True)
    net.to(device)
    check(
        all(
            a is b
            for a, b in zip(
                ps, (p for p in net.parameters() if p.requires_grad), strict=True
            )
        ),
        "optimizer parameter identity",
    )
    if device == "cpu":
        torch.cuda.empty_cache()
    torch.cuda.synchronize()


def participant(pipe, rank, output, recipe, cfg, buffer):
    """One persistent sampler per GPU. The coordinator owns rank zero training."""
    import torch
    from types import SimpleNamespace
    from src.kbat.baseline import runtime
    from src.kbat.science import operators
    from src.kbat.unified import workers, telemetry as tm

    init = {}
    sampler = Sampler(init)
    log(output, rank, init)
    pipe.send(("ready", os.getpid()))
    ctx = None
    row = {}
    while (msg := pipe.recv()) is not None:
        op, *data = msg
        if op == "sleep":
            (step,) = data
            tm.step(step)
            row = dict(cycle=step)
            sampler.sleep(row)
            t = clock()
            stream = None
            if rank:
                if ctx is None:
                    net, ps, _, _ = runtime.setup()
                    ctx = SimpleNamespace(
                        net=net,
                        ps=ps,
                        recipe=recipe,
                        cfg=cfg,
                        stops=runtime.STOPS,
                        grads=buffer[:128],
                    )
                    torch.cuda.manual_seed(42 + rank)
                    stream = torch.cuda.get_rng_state()
                else:
                    move(ctx.net, ctx.ps, "cuda")
            row["to_train"] = clock() - t
            pipe.send((op, step, stream))
        elif op == "wake":
            t = clock()
            if ctx:
                move(ctx.net, ctx.ps, "cpu")
            row["offload"] = clock() - t
            sampler.wake(row)
            pipe.send((op, row["cycle"]))
        elif op == "sync":
            step, fp, path, _ = data
            row["load"] = sampler.load(path, step, fp)
            t = clock()
            row["probe"] = sampler.probe()
            sampler.verify(row)
            row["diagnostics"] = clock() - t
            log(output, rank, row)
            pipe.send((op, step, fp, os.getpid(), row["probe"]))
        elif op == "generate":
            step, fp, path, items = data
            check(sampler.req.lora_int_id == step, "stale request")
            tm.step(step)
            with tm.span("rollout_rank", requests=len(items)):
                workers.sample(
                    sampler.llm,
                    sampler.params,
                    sampler.req,
                    path,
                    step,
                    fp,
                    items,
                    False,
                )
                sampler.sync()
            pipe.send((op, step, fp, os.getpid(), None))
        else:
            step, version, part, denom, lp, _, stream = msg
            check(step == row["cycle"] and not lp, "M1 cycle")
            with tm.span("install"):
                operators.install(ctx.ps, buffer[128])
                check(
                    operators.fingerprint(operators.flat(ctx.ps)) == version, "student"
                )
            ctx.route = SimpleNamespace(denominators=denom)
            rows, new = workers.calculate(
                ctx, part, torch.tensor(list(stream), dtype=torch.uint8)
            )
            torch.cuda.synchronize()
            pipe.send((step, version, rows, new))
            gate = pipe.recv()
            if gate is None:
                return
            check(gate[:2] == (step, version) and len(gate[2]) == 64, "gate")
            pipe.send(gate)


def joint(args, ids):
    """Two real M1 batches, starting from the sealed first update. No resume/export."""
    import shutil
    import torch
    from types import SimpleNamespace
    from research.scientific_config import resolve
    from src.kbat.common import read, write
    from src.kbat.baseline import runtime
    from src.kbat.orchestration.iteration import consume
    from src.kbat.orchestration.state import checksum
    from src.kbat.unified import telemetry as tm, workers
    from src.kbat.unified.device import Device
    from src.kbat.unified.state import State

    class Probe(Device):
        def generate(self, step, adapter, missing):
            # Single-use scratch, no retries or claims against production stores.
            check(
                len(missing) == 128 and (step, adapter) == (self.step, self.fp),
                "coverage",
            )
            for x in missing.values():
                write(
                    self.path / (x.key + ".claim"),
                    dict(
                        step=step,
                        version=self.behavior_version,
                        prompt=digest(x.prompt),
                        seed=x.seed,
                    ),
                    True,
                )
            for rank, child in enumerate(self.roll):
                items = [(j, x) for j, x in missing.items() if j % len(ids) == rank]
                child.pipe.send(("generate", step, adapter, self.path, items))
            for child in self.roll:
                child.result("generate", step, adapter)
            return {
                j: dict(
                    sample=read(self.path / (x.key + ".json")), raw=None, claimed=True
                )
                for j, x in missing.items()
            }

        def score(self, step, items, delivery):
            receipt = super().score(step, items, delivery)
            with tm.span("switch_train"):
                self.transition(step, "sleep")
            return receipt

        def transition(self, step, action):
            # CPU coordinator owns the GPU0 student. Order both directions
            # locally while the seven other GPUs progress independently.
            for child in self.roll[1:]:
                child.pipe.send((action, step))
            if step and action == "wake":
                with tm.span("offload"):
                    move(self.net, self.ps, "cpu")
            self.roll[0].pipe.send((action, step))
            streams = []
            for rank, child in enumerate(self.roll):
                result = child.receive()
                if not rank and step and action == "sleep":
                    with tm.span("to_train"):
                        move(self.net, self.ps, "cuda")
                check(result[:2] == (action, step), "phase mismatch")
                if not step and action == "sleep":
                    streams.append(result[2])
            return streams

        def execute(self, op, parts, calc):
            with tm.span("placement"):
                parts = weighted_parts(op.route, op.recipe, len(ids))
            tm.event("groups", slots=[[v[0] for v in part] for part in parts])
            with tm.span("execute"):
                return super().execute(op, parts, calc)

    recipe, plan = resolve("m1", platform="vast")
    cfg = plan["recipe"]
    ref = args.reference / "step-001"
    rec = read(ref / "commit.json")
    ident = rec["identity"]
    check(
        ident["method"] == "m1"
        and ident["plan"] == digest(plan)
        and rec["cursor"] == 1
        and sha(ref / "state.pt") == rec["sha"],
        "M1 reference",
    )
    packet = torch.load(
        ref / "state.pt", weights_only=True, map_location="cpu", mmap=True
    )
    check(
        packet["identity"] == ident
        and packet["cursor"] == 1
        and checksum(packet) == rec["state"],
        "state checksum",
    )
    svc = Probe(SimpleNamespace(store=args.output), ids, False, dict(host=False))
    svc.inputs(plan, recipe)
    check(shutil.disk_usage("/dev/shm").free >= 72 * 1024**3, "shared memory")
    svc.buffer = torch.empty((129, 132120576), dtype=torch.float32).share_memory_()
    try:
        for rank, card in enumerate(ids):
            svc.roll.append(
                workers.Child(
                    card, participant, rank, args.output, recipe, cfg, svc.buffer
                )
            )
        svc.train = svc.roll[1:]
        os.environ.update(devices.envgpu(ids[0]))
        for child in svc.roll:
            child.ready()
        streams = svc.transition(0, "sleep")
        svc.net, svc.ps, _, _ = runtime.setup()
        svc.frozen = [
            (p, p._version) for p in svc.net.parameters() if not p.requires_grad
        ]
        opt = svc.optimizer(svc.ps, cfg)
        state = State.restore(packet, ident, svc.net, opt, cfg, False)
        check(state.cursor == 1 and len(state.streams) == 4, "reference RNG")
        state.streams.extend(streams[4:])
        move(svc.net, svc.ps, "cpu")
        svc.transition(0, "wake")
        fp, _ = svc.sync(2, state.version, svc.net)
        check(fp == packet["transaction"]["adapter"], "restored adapter")
        for step in (2, 3):
            tm.step(step)
            with tm.span("hybrid_batch"):
                report, tx = consume(recipe, plan, svc.net, opt, state, svc, fp)
                torch.cuda.synchronize()
                check(
                    state.cursor == state.updates == step
                    and tx["before"] != tx["after"],
                    "update",
                )
                with tm.span("switch_rollout"):
                    svc.transition(step, "wake")
                fp, acks = tm.call(
                    "lora_sync", svc.sync, step + 1, state.version, svc.net
                )
                check(
                    acks == [(r, step + 1, state.version, fp) for r in range(len(ids))],
                    "ACK",
                )
                tm.event(
                    "updated", version=state.version, adapter=fp, gate=digest(report)
                )
    finally:
        workers.shutdown(svc.roll)


if __name__ == "__main__":
    main()
