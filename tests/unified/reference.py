"""Measure a fixed legacy or Phase 4 checkout in its own interpreter, never bless results."""

from pathlib import Path
import sys, os, runpy, types, torch, tempfile, subprocess, json, importlib

here = Path(__file__).resolve().parents[1]
fx = types.SimpleNamespace(**runpy.run_path(str(here / "regression/fixtures.py")))
methods = ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat")
cases = ("joint", "skip", "uneven", "zero", "partial", "mixed")


def probabilities(jobs):
    return {
        j: [-8.0 if j % 2 else -5.0] * len(y) for j, _, _, y, w in jobs if w == "SDPO"
    }


def baseline_gate(rows, clip):
    return dict(losses=[(r["j"], r["loss"], r["divisor"]) for r in rows], clip=clip)


def measure(repo, private):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    rev = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    assert rev in (
        "7e53bc67b78bbe46cc9bc2feffbefb09f05a6998",
        "29d4da1a4e40dec691795db765b9cb6027415f79",
    )
    assert not subprocess.check_output(["git", "-C", repo, "status", "--porcelain"])
    phase4 = rev.startswith("29d4")
    sys.path.insert(0, str(repo))
    from research import records
    from src.kbat.baseline import runtime, routing, state
    from src.kbat.common import digest, sha, read
    from src.kbat.objectives import aggregate

    assert Path(runtime.__file__).resolve().is_relative_to(repo)
    pins = read(here / "regression/source_pins.json")
    if phase4:
        from src.kbat.isdpo.step import update
        from src.kbat.orchestration.state import Cursor
    out = {}
    for m in methods:
        sd = m.startswith("isdpo")
        plan = records.config("qwen3-4b", m, "level1", "lab")
        c = plan["recipe"]
        torch.manual_seed(42)
        net = fx.Student()
        ps = list(net.parameters())
        opt = torch.optim.AdamW(
            ps,
            lr=c["lr"],
            betas=tuple(c["adamw_betas"]),
            eps=c["eps"],
            weight_decay=c["weight_decay"],
            foreach=False,
        )
        ema = torch.cat([p.detach() for p in ps]) if sd else None
        if sd:
            src = private / m
            for p, h in pins[m].items():
                assert sha(src / p) == h
            pkg = "control_" + m.replace("-", "_")
            mod = sys.modules[pkg] = types.ModuleType(pkg)
            mod.__path__ = [str(src / "worktree/src/kbat")]
            bi, g, st = [
                importlib.import_module(pkg + "." + f) for f in ("bikl", "g8", "state")
            ]
            if phase4:
                cursor = Cursor("start", ema)
        history = []
        u = 0
        version = "start"
        result = out[m] = dict(plan=digest(plan), sequence=[])
        with tempfile.TemporaryDirectory() as tmp:
            if sd:
                bi.X = Path(tmp)
            for n, name in enumerate(cases, 1):
                pairs, ys, tags = fx.inputs(name)
                jobs = (g if sd else routing).jobs(c, pairs, ys, tags)
                div = routing.divisors(jobs)
                lp = probabilities(jobs)
                sources = {j: "vllm_v1_raw" for j in lp}
                net.events.clear()
                if phase4 and sd:
                    gate, reduced = update(
                        plan, net, opt, cursor, pairs, ys, tags, lp, sources
                    )
                else:
                    opt.zero_grad(set_to_none=True)
                    buf = torch.zeros((129, 257))
                    rows = []
                    if sd:
                        buf[128].copy_(ema)
                        meta = dict(
                            ema=bi.fp(ema), diag=not any(v["D"] for v in history), lp=lp
                        )
                    for rank in range(4):
                        part = [z for z in jobs if z[0] // 8 % 4 == rank]
                        rows += (
                            bi.calculate(net, ps, part, buf, div, meta)
                            if sd
                            else runtime.calculate(net, ps, part, c["arm"], buf, div)
                        )
                    rows.sort(key=lambda x: x["j"])
                    net.zero_grad(set_to_none=True)
                    reduced = (None, None, 1.0)
                    if sd:
                        if jobs:
                            reduced = bi.combine(ps, buf, jobs, rows)
                        fleet = types.SimpleNamespace(
                            members=rows,
                            ps=ps,
                            reduced=reduced,
                            meta=meta,
                            width=4,
                            work=[],
                        )
                        plans = [
                            g.decision(tags[j : j + 8], c["arm"])
                            for j in range(0, 128, 8)
                        ]
                        got = dict(
                            actions=[p.action for p in plans],
                            masks=[p.mask for p in plans],
                            advantage=[p.advantage for p in plans],
                            selected=list(div),
                        )
                        gate = bi.gate(
                            fleet,
                            opt,
                            n,
                            u,
                            version,
                            jobs,
                            tags,
                            got,
                            history,
                            Path(tmp),
                            sources,
                            0.0,
                            0,
                        )
                        history.append(gate)
                    else:
                        if jobs:
                            aggregate([buf[z[0]] for z in jobs], ps)
                        gate = baseline_gate(
                            rows,
                            (
                                float(
                                    torch.nn.utils.clip_grad_norm_(
                                        ps, c["clip_norm"], error_if_nonfinite=True
                                    )
                                )
                                if jobs
                                else 0.0
                            ),
                        )
                    if jobs:
                        opt.step()
                        if sd:
                            version = bi.fp(bi.flat(ps))
                            bi.ema_update(ema, bi.flat(ps))
                        u += 1
                        opt.param_groups[0]["lr"] = (st if sd else state).schedule(
                            c, u
                        )["lr"]
                observation = fx.witness(net, opt, ema, gate, *reduced)
                observation["events"] = list(net.events)
                result["sequence"].append(observation)
    assert not torch.cuda.is_initialized()
    return out


if __name__ == "__main__":
    print(
        json.dumps(measure(*map(Path, sys.argv[1:])), allow_nan=False, sort_keys=True)
    )
