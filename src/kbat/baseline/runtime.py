"""KBAT 1024 G8 training, adapted from both accepted production snapshots. Lazy GPU-only imports."""

import os, random, hashlib, time, math, fcntl
import multiprocessing as mp
import torch
from peft import (
    get_peft_model,
    LoraConfig,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from transformers import AutoModelForCausalLM
from safetensors.torch import load_file
from pathlib import Path
from ..common import read, write, sha, digest, check, js
from ..handoff import WEIGHT, CONFIG, export
from ..objectives import aggregate, unpack
from ..devices import envgpu, reserve
from .loss import update_question
from .loader import dataset
from .core import G, asset, snapshot, profile, tokenizer, prompt_pair, cfg as settings
from .state import verify_state, trajectory_key, schedule
from .models import bind as bind_model
from .scoring_client import score_batch, diagnostics

MODEL = os.environ["KBAT_1024_MODEL"]
GEMMA = MODEL == G
STOPS = settings(MODEL)["eval"]["engine"]["eos"]
model = snapshot(MODEL)


def h(s):
    return digest(s.encode())


def setup():
    assert torch.cuda.device_count() == 1
    random.seed(42)
    torch.manual_seed(42)
    base = AutoModelForCausalLM.from_pretrained(
        str(model),
        local_files_only=True,
        **(
            dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
            if GEMMA
            else dict(dtype=torch.bfloat16)
        ),
    ).to("cuda")
    base.eval()
    probe = None
    with torch.no_grad():
        ref = None
    modules = "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
    net = get_peft_model(
        base,
        LoraConfig(
            r=64,
            lora_alpha=128,
            target_modules=modules,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    if GEMMA:
        init = read(asset(MODEL + "/evidence/initial.json"))
        assert set(init["modules"]) == {
            n for n, m in base.named_modules() if hasattr(m, "lora_A")
        }
        set_peft_model_state_dict(
            net, load_file(str(asset(MODEL + "/evidence/initial.safetensors")))
        )
        assert fingerprint(adapter(net)) == init["fingerprint"]
    net.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    for n, p in net.named_parameters():
        assert p.requires_grad == ("lora_" in n)
        assert p.dtype == (torch.float32 if p.requires_grad else torch.bfloat16)
    params = [p for p in net.parameters() if p.requires_grad]
    assert sum((x.numel() for x in params)) == (119209984 if GEMMA else 132120576) and (
        not net.get_output_embeddings().weight.requires_grad
    )
    drops = [
        m
        for name, m in net.named_modules()
        if "lora_dropout." in name and isinstance(m, torch.nn.Dropout)
    ]
    assert len(drops) == (34 if GEMMA else 36) * 7 and all((m.p == 0.05 for m in drops))
    net.train()
    assert all((m.training for m in drops))
    net.eval()
    assert all((not m.training for m in drops))
    return (net, params, probe, ref)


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


def calculate(net, params, payload, distill, grads, denom):
    result = []
    for j, x, h0, y, w in payload:
        net.zero_grad(set_to_none=True)
        stats = {}
        divisor = denom[j] if isinstance(denom, dict) else denom
        loss = update_question(
            net, x, h0, y, distill, divisor, w, diagnostics=stats, stops=STOPS
        )
        stats["divisor"] = divisor
        assert math.isfinite(loss) and all(
            (p.grad is None for p in net.parameters() if not p.requires_grad)
        )
        assert all((p.grad is not None for p in params))
        vec = torch.cat([p.grad.detach().view(-1) for p in params])
        assert torch.isfinite(vec).all()
        grads[j].copy_(vec)
        del vec
        result.append(
            dict(
                j=j,
                loss=loss,
                **stats or {},
                device=os.environ["CUDA_VISIBLE_DEVICES"],
                prompt=h(js(x)),
                context=h(js(h0)),
                tokens=h(js(y)),
            )
        )
    return result


def helper(conn, arm, shared, grads, rank):
    import traceback

    try:
        torch.set_num_threads(1)
        net, params, probe, ref = setup()
        torch.cuda.manual_seed(42 + rank)
        conn.send(("ready", os.getpid()))
        while True:
            cmd = conn.recv()
            if cmd is None:
                return
            step, ver, payload, denom, rng = cmd
            if rng:
                torch.cuda.set_rng_state(
                    torch.tensor(list(rng["gpu"]), dtype=torch.uint8)
                )
                torch.set_rng_state(torch.tensor(list(rng["cpu"]), dtype=torch.uint8))
                random.setstate(rng["python"])
            torch.cuda.reset_peak_memory_stats()
            gpu = shared.to("cuda")
            with torch.no_grad():
                for p, x in zip(params, unpack(gpu, params), strict=True):
                    p.copy_(x)
            assert torch.equal(gpu, vector(params))
            del gpu
            assert fingerprint(adapter(net)) == ver
            gs = torch.cuda.get_rng_state()
            cs = torch.get_rng_state()
            ps = random.getstate()
            result = calculate(net, params, payload, arm, grads, denom)
            assert (
                torch.equal(gs, torch.cuda.get_rng_state()) != bool(payload)
                and torch.equal(cs, torch.get_rng_state())
                and (ps == random.getstate())
            )
            assert all(
                (p.grad is None for p in net.parameters() if not p.requires_grad)
            )
            conn.send(
                (
                    "done",
                    step,
                    ver,
                    result,
                    torch.cuda.max_memory_allocated(),
                    os.getpid(),
                    dict(
                        gpu=torch.cuda.get_rng_state().numpy().tobytes(),
                        reserved=torch.cuda.max_memory_reserved(),
                        cpu=cs.numpy().tobytes(),
                        python=ps,
                    ),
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

    def __init__(self, devices, arm, params, rng=None):
        self.rng = rng or [None] * (len(devices) - 1)
        self.arm = arm
        self.ps = params
        self.work = []
        self.width = len(devices)
        self.devices = devices
        self.ready = False
        assert 1 <= self.width <= 4 and devices[0] == os.environ["CUDA_VISIBLE_DEVICES"]
        if self.width == 1:
            return
        total = sum((v.numel() for v in params))
        self.flat = torch.empty(total, dtype=torch.float32).share_memory_()
        self.grads = torch.empty((128, total), dtype=torch.float32).share_memory_()
        ctx = mp.get_context("spawn")
        for d in devices[1:]:
            master, peer = ctx.Pipe()
            p = ctx.Process(
                target=helper,
                args=(peer, arm, self.flat, self.grads, len(self.work) + 1),
                daemon=True,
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
        until = time.monotonic() + 900
        while not c.poll(0.3):
            if not p.is_alive() or time.monotonic() > until:
                raise RuntimeError((kind, p.pid, p.exitcode))
        res = c.recv()
        assert res[0] == kind, res
        return res

    def run(self, net, version, step, jobs):
        slots = [v[0] for v in jobs]
        assert slots == sorted(set(slots)) and all((0 <= j < 128 for j in slots))
        from .routing import divisors

        denom = divisors(jobs)
        check(self.width == 4, "expected four training ranks")
        if not self.ready:
            for p, c in self.work:
                self.read(p, c, "ready")
            self.ready = True
        self.flat.copy_(vector(self.ps))
        parts = [
            [v for v in jobs if v[0] // 8 % self.width == j] for j in range(self.width)
        ]
        for (p, c), pack, rng in zip(self.work, parts[1:], self.rng, strict=True):
            c.send((step, version, pack, denom, rng))
        self.rng = []
        rs = calculate(net, self.ps, parts[0], self.arm, self.grads, denom)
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
            self.rng.append(gs)
            ledger.append(
                dict(
                    pid=pid,
                    members=rr,
                    version=ver,
                    device=self.devices[len(ledger)],
                    reserved=gs.get("reserved"),
                    peak=peak,
                    **dict(rank_rng_sha=digest(gs["gpu"])),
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
        if jobs:
            aggregate([self.grads[j[0]] for j in jobs], self.ps)
        return ([r["loss"] for r in rs], ledger)

    def close(self):
        for p, c in self.work:
            if p.is_alive():
                c.send(None)
        for p, c in self.work:
            p.join(60)
            assert p.exitcode == 0
            c.close()


def sampler(conn):
    from ..engine import create

    llm, Params, Request = create(
        model, settings(MODEL)["train"]["context"], training=True, gemma=GEMMA
    )
    conn.send(("ready", os.getpid()))
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        if job is None:
            return
        if job[0] == "sync":
            _, path, fp, step = job
            assert sha(path / WEIGHT) == fp and (
                not llm.llm_engine.has_unfinished_requests()
            )
            if not GEMMA or set(llm.llm_engine.list_loras()) != {step}:
                llm.llm_engine.add_lora(Request(str(step), step, str(path)))
            assert set(llm.llm_engine.list_loras()) == {step}
            conn.send(("synced", step, fp, os.getpid()))
            continue
        path, fp, step, items = job
        check(sha(path / WEIGHT) == fp, "sampler adapter")
        outputs = llm.generate(
            [{"prompt_token_ids": x} for _, x, _ in items],
            [
                Params(
                    temperature=1.0,
                    top_p=0.95,
                    top_k=20,
                    seed=seed,
                    **dict(stop_token_ids=STOPS) if GEMMA else {},
                    max_tokens=8192,
                )
                for _, _, seed in items
            ],
            lora_request=Request(str(step), step, str(path)),
            use_tqdm=False,
        )
        check(
            set(llm.llm_engine.list_loras()) == {step} and sha(path / WEIGHT) == fp,
            "sampler loaded version",
        )
        for (key, x, seed), out in zip(items, outputs, strict=True):
            check(
                list(out.prompt_token_ids) == x and len(out.outputs) == 1,
                "sample prompt",
            )
            y = out.outputs[0]
            result = dict(
                key=key,
                token_ids=list(y.token_ids),
                finish=y.finish_reason,
                **dict(
                    seed=seed, stop_reason=y.stop_reason, prompt_sha=digest(x), cap=8192
                ),
                adapter_sha=fp,
                lora_id=step,
                device=os.environ["CUDA_VISIBLE_DEVICES"],
                pid=os.getpid(),
            )
            write(path / (key + ".json"), dict(record=result, sha=digest(result)), True)
            conn.send(result)


def sample(workers, net, run, cfg, step, version, xs, dest):
    cap = cfg["sampling"]["max_new_tokens"]
    folder = dest / "online"
    folder = folder / f"step-{step:03}"
    folder.mkdir(parents=True, exist_ok=True)
    if (
        cap == 8192
        and (folder / WEIGHT).exists()
        and (folder / "adapter_config.json").exists()
    ):
        assert fingerprint(load_file(str(folder / WEIGHT))) == version
        fp = sha(folder / WEIGHT)
    else:
        fp = save(net, folder, version)
    items = [
        (
            trajectory_key(run, cfg, step, version, j, x),
            x,
            cfg["rollout_seed"] + (step - 1) * cfg["batch"] * cfg["G_route"] + j,
        )
        for j, x in enumerate(xs)
    ]

    def slot(key):
        return folder / (key + ".json")

    if GEMMA:
        for proc, pipe in workers:
            pipe.send(("sync", folder, fp, step))
        for proc, pipe in workers:
            check(
                pipe.poll(600) and pipe.recv() == ("synced", step, fp, proc.pid),
                "pre-dispatch sync",
            )
    from .routing import bind

    bind(cfg, step, version, fp, items, folder)
    todo = []
    for rank, (p, pipe) in enumerate(workers):
        group = [
            item for item in items[rank :: len(workers)] if not slot(item[0]).exists()
        ]
        if group:
            for key, x, seed in group:
                claim = folder / (key + ".claim")
                check(not claim.exists(), "inflight rollout requires reconciliation")
                write(
                    claim,
                    dict(seed=seed, version=version, prompt=digest(x), step=step),
                    True,
                )
            pipe.send((folder, fp, step, group))
            todo.append((pipe, group))
    for pipe, group in todo:
        for k, _, _ in group:
            check(pipe.poll(1800), "worker timeout")
            y = pipe.recv()
            check(y["key"] == k, "trajectory provenance")
            if cap == 8192:
                check(
                    read(slot(k)) == dict(record=y, sha=digest(y)),
                    "durable worker result",
                )
            else:
                write(slot(k), dict(record=y, sha=digest(y)), True)
    result = []
    for k, prompt_ids, seed in items:
        data = read(slot(k))
        r = data["record"]
        if cap == 8192:
            assert (r["seed"], r["prompt_sha"], r["cap"]) == (
                seed,
                digest(prompt_ids),
                cap,
            )
        check("adapter_sha" in r, "missing rollout binding")
        check(
            r["adapter_sha"] == fp and r["lora_id"] == step, "rollout adapter version"
        )
        ids = r["token_ids"]
        check(
            r["finish"] in ("length", "stop")
            and (r["finish"] != "length" or len(ids) == cap),
            "rollout stop",
        )
        check(
            ids and min(ids) >= 0 and (max(ids) < (262208 if GEMMA else 151936)),
            "rollout token",
        )
        check(r["key"] == k and digest(r) == data["sha"], "trajectory state")
        check(
            0 < len(ids) <= cap
            and (not set(ids[:-1]) & set(STOPS))
            and (ids[-1] in STOPS or (len(ids) == cap and r["finish"] == "length")),
            "trajectory stop",
        )
        result.append(ids)
    return (result, fp)


def launch(plan, run, resume):
    dest = Path(plan["directory"])
    cfg = plan["config"]
    n = cfg["train_devices"]
    if resume:
        check(
            read(dest / "plan.json") == plan
            and (not (dest / "complete.json").exists()),
            "resume plan or completed",
        )
    else:
        dest.mkdir(parents=True, exist_ok=False)
        write(dest / "plan.json", plan, True)
        write(dest / "experiment_config_diff.md", js(plan["differences"]), True)
    with (dest / "run.lock").open("a") as lock, reserve(
        n + cfg["sample_devices"]
    ) as devices:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot(MODEL, True)
        workers = []
        ctx = mp.get_context("spawn")
        try:
            for d in devices[n:]:
                os.environ.update(envgpu(d))
                pipe, child = ctx.Pipe()
                p = ctx.Process(target=sampler, args=(child,), daemon=False)
                p.start()
                child.close()
                workers.append((p, pipe))
            os.environ.update(envgpu(devices[0]))
            for p, c in workers:
                check(
                    c.poll(600) and c.recv() == ("ready", p.pid),
                    "sampler initialization",
                )
            return loop(dest, plan, run, devices[:n], workers)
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


def loop(dest, plan, run, devices, workers):
    cfg = plan["config"]
    started = time.monotonic()
    rows, batches, _ = dataset(cfg)
    tok = tokenizer(MODEL)
    net, params, probe, ref = setup()
    frozen = [(p, p._version) for p in net.parameters() if not p.requires_grad]
    torch.cuda.manual_seed(42)
    check(fingerprint(adapter(net)) == cfg["initial"], "initial LoRA")
    version = fingerprint(adapter(net))
    opt = torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=tuple(cfg["adamw_betas"]),
        weight_decay=cfg["weight_decay"],
        eps=cfg["eps"],
        fused=True,
    )
    commits = sorted(dest.glob("commit-???.json"))
    updates = 0
    for i, path in enumerate(commits, 1):
        c = read(path)
        check(
            sha(dest / f"graded-{i:03}.json") == c["scoring"],
            "checkpoint reward digest",
        )
        check(
            c["step"] == i
            and c["before"] == version
            and (c["plan"] == digest(plan))
            and (sha(dest / f"step-{i:03}.json") == c["row"]),
            "commit chain",
        )
        updates += int(c.get("updated", True))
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
            and len(opt.state) == (len(params) if updates else 0)
            and all((v["step"].item() == updates for v in opt.state.values())),
            "optimizer or adapter",
        )
        random.setstate(ck["python"])
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["gpu"])
        check(
            torch.equal(torch.get_rng_state(), ck["cpu"])
            and torch.equal(torch.cuda.get_rng_state(), ck["gpu"])
            and (random.getstate() == ck["python"]),
            "resume RNG",
        )
        check(
            all(
                (
                    torch.equal(v[k].cpu(), ck["optimizer"]["state"][i][k])
                    for i, v in opt.state_dict()["state"].items()
                    for k in ("exp_avg", "exp_avg_sq", "step")
                )
            ),
            "optimizer moments",
        )
        write(
            dest / f"reload-{len(commits):03}-{time.time_ns()}.json",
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
    end = len(batches)
    if commits:
        check(
            opt.param_groups[0]["lr"] == schedule(cfg, updates)["lr"]
            and len(ck["ranks"]) == 3,
            "paired resume",
        )
    fleet = Fleet(devices, True, params, ck["ranks"] if commits else None)
    try:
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
            check(not (dest / "PAUSE").exists(), "paused between steps")
            check(
                opt.param_groups[0]["lr"] == schedule(cfg, updates)["lr"] > 0, "step LR"
            )
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            pairs = [prompt_pair(tok, MODEL, cfg, rows[j]) for j in batch["index"]]
            pairs = [pair for pair in pairs for _ in range(cfg["G_route"])]
            begin_gen = time.monotonic()
            ys, rollout_sha = sample(
                workers, net, run, cfg, step, version, [x for x, _ in pairs], dest
            )
            generation_s = time.monotonic() - begin_gen
            scoring_s = 0.0
            from .routing import jobs as mixed_jobs

            score_start = time.monotonic()
            keys = [
                trajectory_key(run, cfg, step, version, j, x)
                for j, (x, _) in enumerate(pairs)
            ]
            info = dict(
                step=step, version=version, batch=batch, keys=keys, fp=rollout_sha
            )
            req = dest / f"score-{step:03}.json"
            if req.exists():
                assert read(req) == info
            else:
                write(req, info, True)
            grades = None
            receipt = dest / f"graded-{step:03}.json"
            score_batch(dest, cfg, step)
            got = read(receipt)
            assert got["request"] == digest(info)
            grades = got["rewards"]
            from .routing import route

            assert (
                got["version"] == cfg["reward_version"]
                and got["rule"] == settings(MODEL)["reward"]
            )
            assert got["actions"] == [
                route(grades[j : j + 8], cfg["arm"]) for j in range(0, 128, 8)
            ]
            assert got["auto"] == sha(dest / f"auto-{step:03}.json")
            scoring_s = time.monotonic() - score_start
            begin_update = time.monotonic()
            jobs = mixed_jobs(cfg, pairs[:: cfg["G_route"]], ys, grades)
            opt.zero_grad(set_to_none=True)
            losses, ledger = fleet.run(net, version, step, jobs)
            assert losses is not None
            norm = (
                torch.nn.utils.clip_grad_norm_(
                    params, cfg["clip_norm"], error_if_nonfinite=True
                ).item()
                if jobs
                else 0.0
            )
            before = vector(params)
            if not ledger:
                ledger = [
                    dict(
                        pid=os.getpid(),
                        device=devices[0],
                        version=version,
                        members=[dict(j=j, loss=loss) for j, loss in enumerate(losses)],
                    )
                ]
            if jobs:
                opt.step()
            extra = {}
            delta = torch.linalg.vector_norm(vector(params) - before).item()
            del before
            lr = opt.param_groups[0]["lr"]
            check(
                math.isfinite(delta)
                and (delta > 0 if jobs else delta == 0)
                and (lr == schedule(cfg, updates)["lr"])
                and (
                    not jobs
                    or all((opt.state[p]["step"].item() == updates + 1 for p in params))
                )
                and all(
                    (p.grad is None for p in net.parameters() if not p.requires_grad)
                ),
                "finite update",
            )
            extra = dict(
                loss=sum(losses) / len(jobs) if jobs else None,
                lr=lr,
                delta_l2=delta,
                pid=os.getpid(),
                generation_s=generation_s,
                update_s=time.monotonic() - begin_update,
                rollout_sha=rollout_sha,
                before=version,
                finite=True,
            )
            updates += int(bool(jobs))
            if jobs:
                opt.param_groups[0]["lr"] = schedule(cfg, updates)["lr"]
            assert not jobs or all(
                (
                    opt.state[p]["exp_avg"].dtype
                    == opt.state[p]["exp_avg_sq"].dtype
                    == p.grad.dtype
                    == torch.float32
                    for p in params
                )
            )
            extra.update(
                next_lr=opt.param_groups[0]["lr"],
                clipped=norm > cfg["clip_norm"],
                eos=sum((y[-1] in STOPS for y in ys)),
                truncated=sum((y[-1] not in STOPS for y in ys)),
                keys=[
                    trajectory_key(run, cfg, step, version, j, x)
                    for j, (x, _) in enumerate(pairs)
                ],
            )
            extra.update(
                scoring_wait_s=scoring_s,
                rewards=grades,
                denom=len(jobs),
                wall=time.time(),
            )
            from .routing import divisors

            div = divisors(jobs)
            assert {m["j"]: m["divisor"] for z in ledger for m in z["members"]} == div
            assert [j[0] for j in jobs] == got["selected"]
            active = len({v[0] // 8 for v in jobs})
            extra.update(
                divisors=div,
                loss=(
                    sum((loss / div[j[0]] for j, loss in zip(jobs, losses)))
                    if jobs
                    else None
                ),
            )
            assert active == sum((v in ("OPSD", "GRPO") for v in got["actions"]))
            extra.update(
                reward_version=got["version"],
                actions=got["actions"],
                unresolved=got["actions"].count("SKIP_UNRESOLVED"),
                active=active,
                question_weight=1 / active if active else 0,
                updated=bool(jobs),
                updates=updates,
                trained_slots=[j[0] for j in jobs],
                generated_tokens=sum(map(len, ys)),
                reserved=torch.cuda.max_memory_reserved(),
                scoring_sha=sha(receipt),
                binding_sha=sha(dest / f"bound-{step:03}.json"),
            )
            after = fingerprint(adapter(net))
            check(
                (
                    after != version and norm > 0
                    if jobs
                    else after == version and norm == 0
                )
                and all((math.isfinite(x) for x in losses)),
                "update failed",
            )
            net.eval()
            with torch.no_grad(), net.disable_adapter():
                assert all((p._version == v and p.grad is None for p, v in frozen))
            nxt = dest / "online" / f"step-{step + 1:03}"
            nxt.mkdir(exist_ok=True)
            sync_sha = save(net, nxt, after)
            for proc, pipe in workers:
                pipe.send(("sync", nxt, sync_sha, step + 1))
            for proc, pipe in workers:
                check(
                    pipe.poll(600)
                    and pipe.recv() == ("synced", step + 1, sync_sha, proc.pid),
                    "post-step synchronization",
                )
            extra.update(
                sync_sha=sync_sha,
                sync_ranks=[p.pid for p, _ in workers],
                post_version=after,
            )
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
                    online=len(ys),
                    effective=sum((len(j[3]) for j in jobs)),
                    batch=batch,
                    devices=len(devices) + len(workers),
                ),
            )
            state = dict(
                run=run,
                config=cfg,
                step=step,
                cursor=step,
                method={"presentations": sum((len(b["ids"]) for b in batches[:step]))},
                sampler=step,
                version=after,
                adapter=adapter(net),
                optimizer=opt.state_dict(),
                schedule=schedule(cfg, updates),
                **dict(updates=updates),
                **{"ranks": fleet.rng},
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
                python=random.getstate(),
            )
            path = dest / f"state-{step:03}.pt"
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
                    **dict(updates=updates, updated=bool(jobs), scoring=sha(receipt)),
                ),
                True,
            )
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
    if not updates:
        write(dest / "ZERO_UPDATES.json", dict(steps=end, updates=0))
    diagnostics(dest, cfg, end)
    adapter_path = dest / "final"
    if not (dest / "final-files.json").is_file():
        check(not adapter_path.exists(), "unfinished export requires inspection")
        save(net, adapter_path, version)
        write(
            dest / "final-files.json",
            {name: sha(adapter_path / name) for name in (WEIGHT, CONFIG)},
            True,
        )
    from .models import consume

    manifest = adapter_path / "model.json"
    if not manifest.exists():
        export(
            manifest,
            adapter=adapter_path,
            run_id=run,
            method_id=cfg["method_id"],
            steps=end,
            config_sha=plan["config_sha"],
            source="training",
            profile=profile(MODEL),
            binding=bind_model(MODEL, plan["method"], run, updates),
        )
    doc = consume(manifest)
    result = dict(
        path=str(manifest),
        manifest_sha=sha(manifest),
        weight_id=doc["weight_id"],
        updates=updates,
        version=version,
    )
    write(dest / "complete.json", result, True)
    return result
