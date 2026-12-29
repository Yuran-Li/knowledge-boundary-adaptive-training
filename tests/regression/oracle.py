"""Read a clean, fixed production checkout + verified W. Print observations, never update pins."""

from pathlib import Path
import hashlib, sys, runpy, json, subprocess, types, tempfile, importlib, os, itertools
import torch

here = Path(__file__).resolve().parent
fixture = types.SimpleNamespace(**runpy.run_path(str(here / "fixtures.py")))
ref = Path(sys.argv[1]).resolve()
sources = Path(sys.argv[2]).resolve()
assert (
    __debug__
    and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    and not torch.cuda.is_initialized()
)
assert (
    subprocess.check_output(["git", "-C", ref, "rev-parse", "HEAD"]).decode().strip()
    == "7e53bc67b78bbe46cc9bc2feffbefb09f05a6998"
)
assert not subprocess.check_output(["git", "-C", ref, "status", "--porcelain"])
sys.path.insert(0, str(ref))
from research import records
from src.kbat.common import digest, sha
from src.kbat.baseline import routing
from src.kbat import router_b

torch.set_num_threads(1)
pins = json.loads((here / "source_pins.json").read_text())


def restore(method):
    d = sources / method
    for p, h in pins[method].items():
        assert sha(d / p) == h, p
    mod = types.ModuleType("sealed")
    mod.__path__ = [str(d / "worktree/src/kbat")]
    for k in list(sys.modules):
        if k == "sealed" or k.startswith("sealed."):
            del sys.modules[k]
    sys.modules["sealed"] = mod
    return [
        importlib.import_module("sealed." + name)
        for name in ["bikl", "g8", "state", "absorb", "evaluation.g8_level1", "rawprob"]
    ]


def batch(mods, cfg, name, root):
    bi, g, state, *_ = mods
    torch.manual_seed(42)
    net = fixture.Student()
    ps = list(net.parameters())
    opt = torch.optim.AdamW(
        ps,
        lr=cfg["lr"],
        betas=tuple(cfg["adamw_betas"]),
        eps=cfg["eps"],
        weight_decay=cfg["weight_decay"],
        foreach=False,
    )
    pairs, ys, grades = fixture.inputs(name)
    jobs = g.jobs(cfg, pairs, ys, grades)
    plans = [g.decision(grades[i : i + 8], cfg["arm"]) for i in range(0, 128, 8)]
    div = g.divisors(jobs)
    rows = []
    buf = torch.zeros((129, 257))
    ema = bi.flat(ps).flip(0) + 0.3
    buf[128].copy_(ema)
    meta = dict(
        ema=bi.fp(ema),
        diag=True,
        lp={
            j: [-8.0 if j % 2 else -5.0] * len(y)
            for j, x, h, y, w in jobs
            if w == "SDPO"
        },
    )
    opt.zero_grad(set_to_none=True)
    for rank in range(4):
        rows += bi.calculate(
            net, ps, [z for z in jobs if z[0] // 8 % 4 == rank], buf, div, meta
        )
    rows.sort(key=lambda z: z["j"])
    net.zero_grad(set_to_none=True)
    reduced = bi.combine(ps, buf, jobs, rows) if jobs else (None, None, 1.0)
    fleet = types.SimpleNamespace(
        members=rows, ps=ps, reduced=reduced, meta=meta, width=4, work=[]
    )
    got = dict(
        actions=[p.action for p in plans],
        masks=[p.mask for p in plans],
        advantage=[p.advantage for p in plans],
        selected=list(div),
    )
    bi.X = root  # redirect only the original diagnostic writer
    report = bi.gate(
        fleet,
        opt,
        1,
        0,
        "v0",
        jobs,
        grades,
        got,
        [],
        root,
        {j: {} for j in meta["lp"]},
        0.0,
        0,
    )
    if jobs:
        opt.step()
        bi.ema_update(ema, bi.flat(ps))
        opt.param_groups[0]["lr"] = state.schedule(cfg, 1)["lr"]
    return fixture.witness(net, opt, ema, report, *reduced)


def routes(method, cfg, g):
    h = hashlib.sha256()
    for rewards in itertools.product("10UF", repeat=8):
        p = g.decision(rewards, cfg["arm"])
        jobs = [(j,) for j, keep in enumerate(p.mask) if keep]
        h.update(repr((tuple(p), router_b.divisors(jobs))).encode())
    return h.hexdigest()


def observe():
    out = {}
    for m in ("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat"):
        c = records.config("qwen3-4b", m, "level1", "lab")
        cfg = c["recipe"]
        v = out[m] = dict(config=digest(c), scientific_id=c["scientific_id"])
        if m.startswith("isdpo"):
            mods = restore(m)
            v["routes"] = routes(m, cfg, mods[1])
            with tempfile.TemporaryDirectory() as d:
                v["batches"] = {
                    case: batch(mods, cfg, case, Path(d)) for case in fixture.CASES
                }
        else:
            v["routes"] = routes(m, cfg, routing)
    return out


if __name__ == "__main__":
    print(json.dumps(observe(), sort_keys=True, allow_nan=False))
