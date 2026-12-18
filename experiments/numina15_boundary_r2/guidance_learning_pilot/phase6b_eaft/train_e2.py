"""R2 only. Reuse Phase 5A sampling, grading, routing, optimizer and checkpoint code."""

import datetime
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.distributed as dist
from common_e2 import (
    HERE,
    PARENT,
    a,
    digest,
    dump,
    identity,
    load,
    local_modules,
    output,
)
import eaft
import trainer5 as t
import routing


def samples(folder, rank, batch, within, sha, gen, adapter, enc, by, replay):
    slots = list(range(rank, 64, 4))
    seeds = [a.seed(1, within, s) for s in slots]
    raw = folder / f"roll-{rank}.json"
    scored = folder / f"grades-{rank}.json"
    if not raw.exists():
        assert not replay and not scored.exists()
        xs = [enc[batch[s // 8]][0] for s in slots]
        outputs = gen.generate(adapter, sha, xs, seeds, a.config()["cap"], 251 + within)
        dump(raw, dict(sha=sha, ids=batch, seeds=seeds, responses=outputs))
    data = load(raw)
    assert (data["ids"], data["sha"], data["seeds"]) == (batch, sha, seeds)
    outputs = data["responses"]
    assert len(outputs) == 16 and all(
        0 < len(o["token_ids"]) <= 4096 and o["finish_reason"] in ("stop", "length")
        for o in outputs
    )
    if scored.exists():
        grades = load(scored)
    else:
        assert not replay
        items = [
            dict(answer=by[batch[s // 8]]["answer"], text=o["text"])
            for s, o in zip(slots, outputs, strict=True)
        ]
        try:
            grades = t.evaluate_batch(items)
        except RuntimeError as exc:
            if "math_verify.errors.TimeoutException" not in str(exc):
                raise
            from dynamic_k8 import grade_attempts

            attempts = [
                dict(id=batch[s // 8], seed=k, text=o["text"])
                for s, k, o in zip(slots, seeds, outputs, strict=True)
            ]
            grades = grade_attempts(attempts, items, folder / f"timeouts-{rank}.jsonl")
    if len(grades) != 16 or any(
        g["score"] not in (0, 1)
        or g["grade"] not in ("correct", "incorrect", "unparseable")
        or (g["grade"] == "correct") != bool(g["score"])
        for g in grades
    ):
        raise RuntimeError(f"Unresolved training grade, preserve {raw}")
    if not scored.exists():
        dump(scored, grades)
    return [
        (s, o, int(g["score"])) for s, o, g in zip(slots, outputs, grades, strict=True)
    ]


def reconcile(dest, progress, run):
    # A batch becomes durable at latest.pt replacement. Recover the last metric
    # rename after a crash, or reuse pending raw responses against the old adapter.
    assert 250 <= progress <= 500
    batches = dest / "batches"
    for folder in batches.glob("*"):
        n = int(folder.name)
        assert 251 <= n <= min(500, progress + 1)
        if n > progress:
            assert not (folder / "metrics.json").exists()
    for n in range(251, progress + 1):
        f = batches / f"{n:04d}" / "metrics.json"
        if n == progress and not f.exists():
            f.with_name("pending.json").replace(f)
        m = load(f)
        assert m["batch"] == n and m["identity"] == run
        assert all(digest(f.parent / k) == v for k, v in m["files"].items())
    for path in dest.glob("periodic-*.pt"):
        assert int(path.stem.split("-")[1]) <= progress
    assert progress == 500 or not (dest / "round2.pt").exists()


def check_history(dest, state, order):
    # Compare the checkpoint to the committed prefix, including all-SKIP batches.
    steps = 250
    seen = set()
    for n in range(251, state["progress"] + 1):
        m = load(dest / f"batches/{n:04d}/metrics.json")
        start = 8 * (n - 251)
        assert list(m["visits"]) == order[1][start : start + 8]
        steps += int(any(v["action"] != "SKIP" for v in m["visits"].values()))
        assert m["optimizer_updates"] == steps
        for i, v in m["visits"].items():
            assert i not in seen
            seen.add(i)
            assert state["history"][i][-1] == dict(
                v, round=2, optimizer_update=None if v["action"] == "SKIP" else steps
            )
    assert all(len(h) == 1 + int(i in seen) for i, h in state["history"].items())
    assert steps == state["updates"]


def milestone(dest, model, n, cfg):
    if n % cfg["periodic"] == 0:
        t.ck.link(dest / "latest.pt", dest / f"periodic-{n}.pt")
    if n == 500:
        t.ck.link(dest / "latest.pt", dest / "round2.pt")
        t.sync(model, dest / "round2_adapter")


def batches(progress, smoke, last):
    assert 250 <= progress <= last == 500
    if smoke:
        assert progress == 250
    return range(progress + 1, 252 if smoke else last + 1)


def train(dest, smoke):
    cfg = load(HERE / "config.yaml")
    branch = cfg.pop("E2")
    assert cfg == a.config() and branch["last"] == 500 and branch["first"] == 251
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
        assert not smoke and state["e2"] == run and load(dest / "fork.json") == fork
        assert 251 <= state["progress"] <= 500
    else:
        assert (
            state["progress"] == state["updates"] == 250
            and fingerprint == fork["adapter"]
        )
        assert all(
            len(h) == 1 and h[0]["action"] != "SFT" for h in state["history"].values()
        )
        state["e2"] = run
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
            gen = t.Generator(
                dest,
                os.environ["GEN_GPUS"].split(",")[rank],
                output() / f"logs/generator-{rank}.log",
            )
        for n in batches(state["progress"], smoke, branch["last"]):
            start = time.monotonic()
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
            visits, pool, cursor, picks = eaft.plan(state, batch, rewards, bank, within)
            work = t.examples(visits, picks, roll, enc, bank, cfg)
            opt.zero_grad(set_to_none=True)
            for p in params:
                p.grad = torch.zeros_like(p)
            metrics, norms, local = eaft.shard(
                model,
                params,
                work,
                cfg,
                rank,
                4,
                smoke or (n - 1) % cfg["diag_every"] == 0,
            )
            stats = {i: v for part in t.gather(local) for i, v in part.items()}
            assert set(stats) == {
                i for i, v in visits.items() if v["action"] == "SFT" and enc[i][2]
            }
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
            rng = t.gather(t.ck.rng_state())
            if not rank:
                dump(
                    folder / "pending.json",
                    dict(
                        identity=run,
                        batch=n,
                        round=2,
                        visits=visits,
                        eaft=stats,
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
                    "E2",
                    n,
                    "/",
                    end,
                    "updates",
                    state["updates"],
                    "EAFT",
                    len(stats),
                    flush=True,
                )
            dist.barrier()
            if smoke:
                assert stats and 0 < norms["SFT"] < math.inf and norm > 0
                assert all(0 < v["weighted_ce"] < math.inf for v in stats.values())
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
                            eaft=stats,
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
        and os.environ["E2_SESSION"] == identity()["protocol"]
    )
    dest = Path(sys.argv[2]).resolve()
    assert (
        (dest.parent == output() and dest.name.startswith("smoke-"))
        if mode == "smoke"
        else dest == output() / "formal/E"
    )
    train(dest, mode == "smoke")
