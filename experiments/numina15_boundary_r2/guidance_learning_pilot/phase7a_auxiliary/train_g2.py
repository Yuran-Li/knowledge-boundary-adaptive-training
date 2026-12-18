"""Single joint update, isolated smoke and recoverable R2 in the G2 workspace."""

# ruff: noqa: E402, I001
import datetime
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
import g2
from g2 import HERE, a, t, routing
from common_e2 import PARENT, digest, dump, identity, load, local_modules, output
from train_e2 import samples, reconcile, check_history, milestone, batches
from worker_g2 import Generator


def train(dest, smoke):
    cfg, branch = g2.config()
    coefficient = branch["lambda_aux"]
    rank = int(os.environ["LOCAL_RANK"])
    assert int(os.environ["WORLD_SIZE"]) == 4 and 0 <= rank < 4
    run = identity()
    assert (
        local_modules().items() <= load(output() / "protocol.json")["modules"].items()
    )
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=45))
    model, params, _, _ = t.setup()
    params = list(params)
    model.train()
    original = load(a.ARCHIVE / "phase2_learning_comparison_461/smoke_verified.json")[
        "checks"
    ]["relation_opsd"]["initial"]
    assert t.fingerprint(model) == original
    opt = torch.optim.AdamW(
        params,
        lr=cfg["lr"],
        betas=tuple(cfg["betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
    )
    by = {r["id"]: r for r in a.manifest()}
    seal = load(a.R1_INPUTS / "freeze.json")
    order = a.schedule(by)
    enc = load(a.R1_INPUTS / "cache/encoded.json")
    bank = load(a.R1_INPUTS / "cache/bank.json")
    latest = dest / "latest.pt"
    dest.mkdir(parents=True, exist_ok=True)
    resume = latest.exists()
    args = (model, opt, order, seal["manifest"], seal["config"], rank)
    state = t.ck.load(latest if resume else a.SHARED_R1, *args)
    fingerprint = t.fingerprint(model)
    assert len(set(t.gather(fingerprint))) == 1
    fork = dict(
        identity=run,
        sha=PARENT,
        adapter=load(a.R1_INPUTS / "formal/A/fork.json")["adapter"],
        parent_config=seal["config"],
        child_config=digest(HERE / "config.yaml"),
        updates=250,
    )
    if resume:
        assert not smoke and state["g2"] == run and load(dest / "fork.json") == fork
        assert 251 <= state["progress"] <= 500
    else:
        assert (
            state["progress"] == state["updates"] == 250
            and fingerprint == fork["adapter"]
        )
        assert all(
            len(h) == 1 and h[0]["action"] != "SFT" for h in state["history"].values()
        )
        state["g2"] = run
        if (dest / "fork.json").exists():
            assert load(dest / "fork.json") == fork
    assert all(int(v["step"]) == state["updates"] for v in opt.state.values())
    if not rank:
        reconcile(dest, state["progress"], run)
        if resume:
            check_history(dest, state, order)
        if not resume:
            dump(dest / "fork.json", fork)
        else:
            milestone(dest, model, state["progress"], cfg)
    dist.barrier()
    end = 251 if smoke else branch["last"]
    gen = None
    try:
        if not smoke and state["progress"] < end:
            gen = Generator(
                dest,
                os.environ["GEN_GPUS"].split(",")[rank],
                output() / f"logs/generator-{rank}.log",
            )
        for n in batches(state["progress"], smoke, branch["last"]):
            if not rank and (output().parent / "PAUSE").exists():
                raise RuntimeError("PAUSE set at batch boundary")
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            within = n - 251
            batch = order[1][8 * within : 8 * (within + 1)]
            assert len(batch) == 8 and state["progress"] == n - 1
            folder = dest / "batches" / f"{n:04d}"
            folder.mkdir(parents=True, exist_ok=True)
            adapter = dest / "rollout_adapter"
            msg = [t.sync(model, adapter) if not rank else None]
            dist.broadcast_object_list(msg, src=0)
            sha = msg[0]
            src = a.R1_INPUTS / "formal/A/batches/0251" if smoke else folder
            records = samples(
                src, rank, batch, within, sha, gen, adapter, enc, by, smoke
            )
            allitems = sorted(item for part in t.gather(records) for item in part)
            assert [s for s, _, _ in allitems] == list(range(64))
            roll = {i: [] for i in batch}
            rewards = {i: [] for i in batch}
            for s, o, g in allitems:
                roll[batch[s // 8]].append(o)
                rewards[batch[s // 8]].append(g)
            visits, pool, cursor, picks = g2.plan(
                state, batch, rewards, bank, within, coefficient
            )
            work = g2.examples(visits, roll, enc, bank, cfg, coefficient)
            generated = time.monotonic()
            opt.zero_grad(set_to_none=True)
            for p in params:
                p.grad = torch.zeros_like(p)
            metrics, norms, local = g2.shard(
                model,
                params,
                work,
                cfg,
                rank,
                4,
                smoke or (n - 1) % cfg["diag_every"] == 0,
            )
            events = [item for part in t.gather(local) for item in part]
            stats, active, total = g2.summarize(visits, events, coefficient)
            auxiliary = [i for i, v in visits.items() if v["aux"]]
            assert math.isclose(
                total, sum(v[3] for v in metrics.values()), abs_tol=2e-6, rel_tol=2e-5
            )
            backward = time.monotonic()
            norm = 0.0
            if work:
                t.sum_grads([p.grad for p in params])
                norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        params, cfg["clip"], error_if_nonfinite=True
                    )
                )
                opt.step()
            routing.commit(state, visits, pool, cursor, 2, bool(work))
            peaks = t.gather(torch.cuda.max_memory_allocated())
            rng = t.gather(t.ck.rng_state())
            if not rank:
                dump(
                    folder / "pending.json",
                    dict(
                        identity=run,
                        batch=n,
                        round=2,
                        visits=visits,
                        generated_tokens=sum(
                            len(o["token_ids"]) for _, o, _ in allitems
                        ),
                        questions=stats,
                        auxiliary=auxiliary,
                        active=active,
                        total=total,
                        lambda_aux=coefficient,
                        clipped=norm > cfg["clip"],
                        peak_trainer_bytes=max(peaks),
                        rank_peaks=peaks,
                        stages=dict(
                            rollout_grade=generated - start,
                            backward=backward - generated,
                            reduce_step=time.monotonic() - backward,
                        ),
                        optimizer_updates=state["updates"],
                        grad_norm=norm,
                        grad_by_objective=norms,
                        components=metrics,
                        seconds=time.monotonic() - start,
                        sha=sha,
                        files={f.name: digest(f) for f in folder.glob("*-*.json")},
                    ),
                )
                t.ck.save(
                    latest,
                    model,
                    opt,
                    state,
                    rng,
                    order,
                    seal["manifest"],
                    seal["config"],
                )
                (folder / "pending.json").replace(folder / "metrics.json")
                milestone(dest, model, n, cfg)
                print(
                    "G2",
                    n,
                    "/",
                    end,
                    "updates",
                    state["updates"],
                    "aux SFT",
                    len(auxiliary),
                    flush=True,
                )
            dist.barrier()
            if smoke:
                assert (
                    auxiliary
                    and 0 < norms["OPSD"] < math.inf
                    and 0 < norms["SFT"] < math.inf
                    and norm > 0
                )
                assert all(0 < stats[i]["weighted_aux"] < math.inf for i in auxiliary)
                updated = t.fingerprint(model)
                assert updated != fingerprint and len(set(t.gather(updated))) == 1
                with torch.no_grad():
                    params[0].zero_()
                opt.state.clear()
                torch.rand(1, device="cuda")
                assert (
                    t.ck.load(latest, *args) == state
                    and t.fingerprint(model) == updated
                )
                assert opt.state and all(
                    int(v["step"]) == 251 for v in opt.state.values()
                )
                assert torch.equal(torch.cuda.get_rng_state(), rng[rank]["cuda"])
                ranks = t.gather(rank)
                if not rank:
                    dump(
                        dest / "passed.json",
                        dict(
                            identity=run,
                            ranks=ranks,
                            parent=fingerprint,
                            updated=updated,
                            first=batch,
                            questions=stats,
                            auxiliary=auxiliary,
                            peaks=peaks,
                            total=total,
                            norm=norm,
                            norms=norms,
                            restored=True,
                        ),
                    )
    finally:
        if gen:
            gen.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    mode = sys.argv[1]
    assert (
        mode in ("smoke", "formal")
        and os.environ["G2_SESSION"] == identity()["protocol"]
    )
    dest = Path(sys.argv[2]).resolve()
    assert (
        (dest.parent == output() and dest.name.startswith("smoke-"))
        if mode == "smoke"
        else dest == output() / "formal/G"
    )
    train(dest, mode == "smoke")
