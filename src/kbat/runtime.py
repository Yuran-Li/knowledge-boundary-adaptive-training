"""Formal400 train_run / fast_train / grad_shards. Lazy GPU-only imports."""

import os, random, hashlib, time, math, fcntl
import multiprocessing as mp
import torch
from peft import (
    get_peft_model,
    LoraConfig,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoTokenizer, AutoModelForCausalLM
from safetensors.torch import load_file
from .common import ROOT, read, write, sha, digest, check, js
from .handoff import validate_base, snapshot, consume, WEIGHT
from .objectives import update_question, unpack, aggregate
from .devices import envgpu, reserve
from .methods import method
from .train import save_model, dataset, diff_markdown
from .state import verify_state, trajectory_key

model = snapshot()


def h(s):
    return digest(s.encode())


def setup():
    assert torch.cuda.device_count() == 1
    random.seed(42)
    torch.manual_seed(42)
    base = AutoModelForCausalLM.from_pretrained(
        str(model), dtype=torch.bfloat16, local_files_only=True
    ).to("cuda")
    base.eval()
    probe = torch.tensor([[42, 43]], device="cuda")
    with torch.no_grad():
        ref = base(probe).logits.detach()
    modules = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
    net = get_peft_model(
        base,
        LoraConfig(
            r=64,
            lora_alpha=128,
            target_modules=modules,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    with net.disable_adapter(), torch.no_grad():
        assert torch.equal(net(probe).logits, ref)
    for n, p in net.named_parameters():
        assert p.requires_grad == ("lora_" in n)
        assert p.dtype == (torch.float32 if p.requires_grad else torch.bfloat16)
    params = [p for p in net.parameters() if p.requires_grad]
    assert (
        sum(x.numel() for x in params) == 132120576
        and not net.get_output_embeddings().weight.requires_grad
    )
    return net, params, probe, ref


def fingerprint(state):
    hashobj = hashlib.sha256()
    for n, v in sorted(state.items()):
        hashobj.update(n.encode())
        hashobj.update(v.detach().cpu().contiguous().numpy().tobytes())
    return hashobj.hexdigest()


def adapter(net):
    return {k: v.detach().cpu() for k, v in get_peft_model_state_dict(net).items()}


def save(net, dirpath, expected):
    net.save_pretrained(str(dirpath), save_embedding_layers=False)
    file = dirpath / "adapter_model.safetensors"
    saved = load_file(str(file))
    assert fingerprint(saved) == expected
    return sha(file)


def vector(params):
    return torch.cat([x.detach().view(-1) for x in params])


def calculate(net, params, payload, distill, grads):
    result = []
    for j, x, h0, y, w in payload:
        net.zero_grad(set_to_none=True)
        loss = update_question(net, x, h0, y, distill, 8, w)
        assert math.isfinite(loss) and all(
            p.grad is None for p in net.parameters() if not p.requires_grad
        )
        assert all(p.grad is not None for p in params)
        vec = torch.cat([p.grad.detach().view(-1) for p in params])
        assert torch.isfinite(vec).all()
        grads[j].copy_(vec)
        del vec
        result.append(
            dict(
                j=j,
                loss=loss,
                device=os.environ["CUDA_VISIBLE_DEVICES"],
                prompt=h(js(x)),
                context=h(js(h0)),
                tokens=h(js(y)),
            )
        )
    return result


def helper(conn, arm, shared, grads):
    import traceback

    try:
        torch.set_num_threads(1)
        net, params, probe, ref = setup()
        conn.send(("ready", os.getpid()))
        while True:
            cmd = conn.recv()
            if cmd is None:
                return
            step, ver, payload = cmd
            torch.cuda.reset_peak_memory_stats()
            gpu = shared.to("cuda")
            with torch.no_grad():
                for p, x in zip(params, unpack(gpu, params), strict=True):
                    p.copy_(x)
            assert torch.equal(gpu, vector(params))
            del gpu
            if step in [1, 50, 51, 100] or "checked" not in locals():
                assert fingerprint(adapter(net)) == ver
                checked = True
            gs = torch.cuda.get_rng_state()
            cs = torch.get_rng_state()
            ps = random.getstate()
            result = calculate(net, params, payload, arm, grads)
            assert (
                torch.equal(gs, torch.cuda.get_rng_state())
                and torch.equal(cs, torch.get_rng_state())
                and ps == random.getstate()
            )
            assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
            conn.send(
                (
                    "done",
                    step,
                    ver,
                    result,
                    torch.cuda.max_memory_allocated(),
                    os.getpid(),
                    h(gs.numpy().tobytes().hex()),
                )
            )
    except Exception:
        msg = traceback.format_exc()
        print(msg, flush=True)
        try:
            conn.send(("error", msg))
        except Exception:
            pass
        raise
    finally:
        conn.close()


class Fleet:
    def __init__(self, devices, arm, params):
        self.arm = arm
        self.ps = params
        self.work = []
        self.width = len(devices)
        self.ready = False
        assert 1 <= self.width <= 4 and devices[0] == os.environ["CUDA_VISIBLE_DEVICES"]
        if self.width == 1:
            return
        total = sum(v.numel() for v in params)
        self.flat = torch.empty(total, dtype=torch.float32).share_memory_()
        self.grads = torch.empty((8, total), dtype=torch.float32).share_memory_()
        ctx = mp.get_context("spawn")
        for d in devices[1:]:
            master, peer = ctx.Pipe()
            p = ctx.Process(
                target=helper, args=(peer, arm, self.flat, self.grads), daemon=True
            )
            before = os.environ.copy()
            try:
                os.environ.update(envgpu(d))
                p.start()
            finally:
                for k in set(os.environ) - set(before):
                    del os.environ[k]
                os.environ.update(before)
            peer.close()
            self.work.append((p, master))

    def read(self, p, c, kind):
        until = time.monotonic() + 240
        while not c.poll(0.3):
            if not p.is_alive() or time.monotonic() > until:
                raise RuntimeError((kind, p.pid, p.exitcode))
        res = c.recv()
        assert res[0] == kind, res
        return res

    def run(self, net, version, step, jobs):
        assert len(jobs) == 8 and [x[0] for x in jobs] == list(range(8))
        if self.width == 1:
            return None, []
        if not self.ready:
            for p, c in self.work:
                self.read(p, c, "ready")
            self.ready = True
        self.flat.copy_(vector(self.ps))
        parts = [jobs[j :: self.width] for j in range(self.width)]
        for (p, c), pack in zip(self.work, parts[1:], strict=True):
            c.send((step, version, pack))
        rs = calculate(net, self.ps, parts[0], self.arm, self.grads)
        ledger = [
            dict(
                pid=os.getpid(),
                members=rs[:],
                version=version,
                device=os.environ["CUDA_VISIBLE_DEVICES"],
            )
        ]
        for p, c in self.work:
            tag, st, ver, rr, peak, pid, gs = self.read(p, c, "done")
            assert (st, ver, pid) == (step, version, p.pid)
            ledger.append(
                dict(
                    pid=pid,
                    members=rr,
                    version=ver,
                    device=rr[0]["device"],
                    peak=peak,
                    constant_rng_sha=gs,
                )
            )
            rs.extend(rr)
        rs.sort(key=lambda v: v["j"])
        for r, (j, x, h0, y, w) in zip(rs, jobs, strict=True):
            assert (r["j"], r["prompt"], r["context"], r["tokens"]) == (
                j,
                h(js(x)),
                h(js(h0)),
                h(js(y)),
            )
        net.zero_grad(set_to_none=True)
        aggregate(self.grads, self.ps)
        return [r["loss"] for r in rs], ledger

    def close(self):
        for p, c in self.work:
            if p.is_alive():
                c.send(None)
        for p, c in self.work:
            p.join(60)
            assert p.exitcode == 0
            c.close()


def sampler(conn, smoke):
    from .engine import create

    llm, Params, Request = create(model, 8192, training=True)
    if smoke:
        conn.send(("ready", os.getpid()))
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        path, fp, step, items = job
        check(sha(path / WEIGHT) == fp, "sampler adapter")
        outputs = llm.generate(
            [{"prompt_token_ids": x} for _, x, _ in items],
            [
                Params(temperature=0.7, top_p=0.8, top_k=20, seed=seed, max_tokens=4096)
                for _, _, seed in items
            ],
            lora_request=Request(str(step), step, str(path)),
            use_tqdm=False,
        )
        check(
            set(llm.llm_engine.list_loras()) == {step} and sha(path / WEIGHT) == fp,
            "sampler loaded version",
        )
        for (key, x, _), out in zip(items, outputs, strict=True):
            check(
                list(out.prompt_token_ids) == x and len(out.outputs) == 1,
                "sample prompt",
            )
            y = out.outputs[0]
            conn.send(
                dict(
                    key=key,
                    token_ids=list(y.token_ids),
                    finish=y.finish_reason,
                    adapter_sha=fp,
                    lora_id=step,
                    device=os.environ["CUDA_VISIBLE_DEVICES"],
                    pid=os.getpid(),
                )
            )


def sample(workers, net, run, cfg, step, version, xs, dest):
    folder = dest / "online"
    folder.mkdir(exist_ok=True)
    fp = save(net, folder, version)
    items = [
        (
            trajectory_key(run, cfg, step, version, j, x),
            x,
            cfg["rollout_seed"] + (step - 1) * 8 + j,
        )
        for j, x in enumerate(xs)
    ]

    def slot(key):
        return folder / (key + ".json")

    todo = []
    for rank, (p, pipe) in enumerate(workers):
        group = [
            item for item in items[rank :: len(workers)] if not slot(item[0]).exists()
        ]
        if group:
            pipe.send((folder, fp, step, group))
            todo.append((pipe, group))
    for pipe, group in todo:
        for k, _, _ in group:
            check(pipe.poll(1800), "worker timeout")
            y = pipe.recv()
            check(y["key"] == k, "trajectory provenance")
            write(slot(k), dict(record=y, sha=digest(y)), True)
    result = []
    for k, _, _ in items:
        data = read(slot(k))
        r = data["record"]
        if "adapter_sha" in r:
            check(
                r["adapter_sha"] == fp and r["lora_id"] == step,
                "rollout adapter version",
            )
        ids = r["token_ids"]
        check(
            r["finish"] in ("length", "stop")
            and (r["finish"] != "length" or len(ids) == 4096),
            "rollout stop",
        )
        check(ids and min(ids) >= 0 and max(ids) < 151936, "rollout token")
        check(r["key"] == k and digest(r) == data["sha"], "trajectory state")
        check(
            0 < len(ids) <= 4096
            and not set(ids[:-1]) & {151645, 151643}
            and (
                ids[-1] in (151645, 151643)
                or len(ids) == 4096
                and r["finish"] == "length"
            ),
            "trajectory stop",
        )
        result.append(ids)
    return result, fp


def launch(plan, run, resume, parent=None):
    dest = ROOT / "runs/train" / run
    cfg = plan["config"]
    n = cfg["train_devices"]
    if resume:
        if plan.get("smoke"):
            check(len(list(dest.glob("commit-???.json"))) == 2, "smoke requires step 2")
        check(
            read(dest / "plan.json") == plan and not (dest / "complete.json").exists(),
            "resume plan or completed",
        )
    else:
        dest.mkdir(parents=True, exist_ok=False)
        write(dest / "plan.json", plan, True)
        write(dest / "experiment_config_diff.md", diff_markdown(plan), True)
    with (dest / "run.lock").open("a") as lock, reserve(
        n + cfg["sample_devices"]
    ) as devices:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        validate_base()
        workers = []
        ctx = mp.get_context("spawn")
        try:
            for d in devices[n:]:
                os.environ.update(envgpu(d))
                pipe, child = ctx.Pipe()
                # A vLLM sampler may itself spawn an engine process.
                p = ctx.Process(
                    target=sampler, args=(child, bool(plan.get("smoke"))), daemon=False
                )
                p.start()
                child.close()
                workers.append((p, pipe))
            os.environ.update(envgpu(devices[0]))
            if plan.get("smoke"):
                for p, c in workers:
                    check(
                        c.poll(600) and c.recv() == ("ready", p.pid),
                        "sampler initialization",
                    )
            return loop(dest, plan, run, devices[:n], workers, parent)
        finally:
            for p, c in workers:
                try:
                    if p.is_alive():
                        c.send(None)
                except (BrokenPipeError, EOFError):
                    pass
                finally:
                    c.close()
            for p, c in workers:
                p.join(60)
                if p.is_alive():
                    p.terminate()
                    p.join()
                check(p.exitcode == 0, "online sampler exit")


def loop(dest, plan, run, devices, workers, parent):
    cfg = plan["config"]
    smoke = plan.get("smoke")
    started = time.monotonic()
    policy = method(cfg)
    rows, batches, _ = dataset(cfg)
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    net, params, probe, ref = setup()
    check(fingerprint(adapter(net)) == cfg["initial"], "initial LoRA")
    if parent:
        from pathlib import Path

        pm = consume(parent)
        check(pm["kind"] == "lora" and pm["weight_id"] == plan["parent"], "fork")
        parent_state = load_file(str(Path(pm["adapter_path"]) / WEIGHT))
        check(parent_state.keys() == adapter(net).keys(), "parent topology")
        set_peft_model_state_dict(net, parent_state)
        check(fingerprint(adapter(net)) == fingerprint(parent_state), "parent load")
    version = fingerprint(adapter(net))
    opt = torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=tuple(cfg["adamw_betas"]),
        weight_decay=cfg["weight_decay"],
        eps=cfg["eps"],
    )
    commits = sorted(dest.glob("commit-???.json"))
    if smoke:
        check(len(commits) in (0, smoke["pause"]), "smoke resume cursor")
    for i, path in enumerate(commits, 1):
        c = read(path)
        check(
            c["step"] == i
            and c["before"] == version
            and c["plan"] == digest(plan)
            and sha(dest / f"step-{i:03}.json") == c["row"],
            "commit chain",
        )
        version = c["version"]
    if commits:
        path = dest / c["file"]
        check(sha(path) == c["sha"], "checkpoint digest")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        verify_state(ck, run, cfg, len(commits), version)
        set_peft_model_state_dict(net, ck["adapter"])
        opt.load_state_dict(ck["optimizer"])
        check(
            fingerprint(adapter(net)) == version
            and len(opt.state) == len(params)
            and all(v["step"].item() == len(commits) for v in opt.state.values()),
            "optimizer or adapter",
        )
        random.setstate(ck["python"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        if smoke:
            check(
                torch.equal(torch.get_rng_state(), ck["cpu"])
                and torch.equal(torch.cuda.get_rng_state(), ck["gpu"])
                and random.getstate() == ck["python"],
                "resume RNG",
            )
            check(
                all(
                    torch.equal(v[k].cpu(), ck["optimizer"]["state"][i][k])
                    for i, v in opt.state_dict()["state"].items()
                    for k in ("exp_avg", "exp_avg_sq", "step")
                ),
                "optimizer moments",
            )
            write(
                dest / "reload.json",
                dict(
                    step=ck["step"],
                    cursor=ck["cursor"],
                    pid=os.getpid(),
                    version=version,
                    checkpoint=sha(path),
                    schedule=ck["schedule"],
                    rng_equal=True,
                    optimizer_equal=True,
                    states=len(opt.state),
                ),
                True,
            )
    end = (smoke["end"] if commits else smoke["pause"]) if smoke else len(batches)
    fleet = Fleet(devices, policy.online, params)
    try:
        if smoke:
            for p, c in fleet.work:
                check(fleet.read(p, c, "ready")[1] == p.pid, "training rank")
            fleet.ready = True
            print(
                js(
                    dict(
                        event="training_ready",
                        pid=os.getpid(),
                        initialized=time.monotonic() - started,
                        begin=len(commits),
                        end=end,
                        devices=devices,
                    )
                ),
                flush=True,
            )
        for step, batch in enumerate(batches[len(commits) : end], len(commits) + 1):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            pairs = [policy.encode(tok, rows[j]) for j in batch["index"]]
            begin_gen = time.monotonic()
            ys, rollout_sha = (
                sample(
                    workers, net, run, cfg, step, version, [x for x, _ in pairs], dest
                )
                if policy.online
                else ([None] * len(pairs), None)
            )
            generation_s = time.monotonic() - begin_gen if policy.online else 0
            begin_update = time.monotonic()
            jobs = [
                (j, x, h, *policy.supervision(h, ys[j]))
                for j, (x, h) in enumerate(pairs)
            ]
            opt.zero_grad(set_to_none=True)
            losses, ledger = fleet.run(net, version, step, jobs)
            if losses is None:
                losses = [
                    update_question(net, x, h, y, policy.online, len(jobs), w)
                    for _, x, h, y, w in jobs
                ]
            norm = torch.nn.utils.clip_grad_norm_(
                params, cfg["clip_norm"], error_if_nonfinite=True
            ).item()
            if smoke:
                before = vector(params)
                if not ledger:
                    ledger = [
                        dict(
                            pid=os.getpid(),
                            device=devices[0],
                            version=version,
                            members=[
                                dict(j=j, loss=loss) for j, loss in enumerate(losses)
                            ],
                        )
                    ]
            opt.step()
            extra = {}
            if smoke:
                delta = torch.linalg.vector_norm(vector(params) - before).item()
                del before
                lr = opt.param_groups[0]["lr"]
                check(
                    math.isfinite(delta)
                    and delta > 0
                    and lr == cfg["lr"]
                    and all(opt.state[p]["step"].item() == step for p in params)
                    and all(
                        p.grad is None for p in net.parameters() if not p.requires_grad
                    ),
                    "smoke update",
                )
                extra = dict(
                    loss=sum(losses) / 8,
                    lr=lr,
                    delta_l2=delta,
                    pid=os.getpid(),
                    generation_s=generation_s,
                    update_s=time.monotonic() - begin_update,
                    rollout_sha=rollout_sha,
                    before=version,
                    finite=True,
                )
            after = fingerprint(adapter(net))
            check(
                after != version and norm > 0 and all(math.isfinite(x) for x in losses),
                "update failed",
            )
            if smoke or step in (1, 50, 100):
                net.eval()
                with torch.no_grad(), net.disable_adapter():
                    check(torch.equal(net(probe).logits, ref), "base changed")
            row = dest / f"step-{step:03}.json"
            write(
                row,
                dict(
                    step=step,
                    losses=losses,
                    **extra,
                    norm=norm,
                    seconds=time.monotonic() - start,
                    peak=torch.cuda.max_memory_allocated(),
                    shards=ledger,
                    online=len(jobs) if policy.online else 0,
                    effective=sum(len(j[3]) for j in jobs),
                    batch=batch,
                    devices=len(devices) + len(workers),
                ),
            )
            state = dict(
                run=run,
                config=cfg,
                step=step,
                cursor=step,
                method={"presentations": 8 * step},
                sampler=step,
                version=after,
                adapter=adapter(net),
                optimizer=opt.state_dict(),
                schedule=dict(step=step, kind="constant", lr=cfg["lr"]),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
                python=random.getstate(),
            )
            path = dest / (
                f"epoch-{step//50}.pt" if step % 50 == 0 else f"state-{step%2}.pt"
            )
            torch.save(state, dest / "pending.pt")
            (dest / "pending.pt").replace(path)
            write(
                dest / f"commit-{step:03}.json",
                dict(
                    step=step,
                    file=path.name,
                    sha=sha(path),
                    version=after,
                    before=version,
                    row=sha(row),
                    plan=digest(plan),
                ),
                True,
            )
            if smoke:
                trace = dict(
                    event="step_committed",
                    step=step,
                    version=after,
                    total_s=time.monotonic() - start,
                    **extra,
                )
                write(dest / f"timing-{step:03}.json", trace, True)
                print(js(trace), flush=True)
            version = after
    finally:
        fleet.close()
    if smoke and end == smoke["pause"]:
        return dict(paused=end, version=version)
    result = save_model(
        dest / f"checkpoint-{end}-{time.time_ns()}",
        lambda p: save(net, p, version),
        dict(
            run_id=run,
            method_id=cfg["method_id"],
            steps=end,
            config_sha=plan["config_sha"],
            source="smoke" if smoke else "training",
        ),
    )
    write(dest / "complete.json", result, True)
    return result
