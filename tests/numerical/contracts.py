"""Compare synthetic input, history, prefill and evaluation contracts to sealed workers."""

import sys, os, json, tempfile, types, importlib
from pathlib import Path
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.kbat.common import digest, write, sha, read
from src.kbat.evaluation.protocol import config, generation
from src.kbat.isdpo import evaluation, inputs
from src.kbat.orchestration.simulation import Simulation, initial
from research.scientific_config import resolve, I_METHODS


def sealed(method):
    path = Path(sys.argv[1]).resolve() / method
    for f, h in read(root / "tests/regression/source_pins.json")[method].items():
        assert sha(path / f) == h
    pkg = "worker_" + method.replace("-", "_")
    old = sys.modules[pkg] = types.ModuleType(pkg)
    old.__path__ = [str(path / "worktree/src/kbat")]
    return [
        importlib.import_module(pkg + "." + name)
        for name in ("g8", "state", "absorb", "rawprob", "evaluation.g8_level1")
    ]


def roster(b):
    n = evaluation.COUNTS[b][0] + (2 if b in ("MATH500", "Omni") else 0)
    return [
        dict(id=b + str(i), bench=b, pilot=i < 100, seeds=[11, 12, 13], prompt=[2, i])
        for i in range(n)
    ]


def level1(recipe, worker):
    worker.roster = roster
    cfg, out = evaluation.catalog(config("external"), roster)
    assert (cfg, out) == worker.catalog()
    seal = {k: digest(k) for k in ("weight_id", "config_sha", "code", "manifest_sha")}
    model = dict(
        run_id=evaluation.RUN + "-I-SDPO-1024",
        steps=64,
        method_id=recipe.method_id,
        kind="lora",
        source="training",
        **seal,
    )
    for bad in (False, True):
        m = model | dict(steps=63) if bad else model
        for f, a in ((worker.authorize, "I-SDPO-1024"), (evaluation.authorize, recipe)):
            try:
                f(a, m, seal)
            except ValueError:
                assert bad
            else:
                assert not bad
    table = {generation(model, x): z for z, r, x in out}
    for z, r, x in out:
        key = generation(model, x)
        worker.guard(key, cfg, x, model, table, cfg)
        evaluation.guard(recipe, key, cfg, x, model, table, cfg)
    try:
        evaluation.guard(recipe, key, cfg, x | dict(seed=-1), model, table, cfg)
    except ValueError:
        pass
    else:
        raise AssertionError("forged seed")
    return digest(out)


class Pipe:
    def __init__(self, sim, rank):
        self.sim, self.rank = sim, rank

    def send(self, args):
        tag, _, fp, step, requests = args
        assert tag == "prefill" and step == 1
        with torch.no_grad():
            self.values = self.sim.prefill(self.rank, fp, requests)

    def poll(self, timeout):
        return timeout == 1800

    def recv(self):
        return "raw", self.values


def compare(recipe, plan, tmp):
    g, state, absorb, raw, worker = sealed(recipe.method)
    cfg = plan["recipe"]
    g.ROOT = tmp / "run/worktree"
    src = tmp / "qwen1024-phase2-native-minimal-b-g8-8k-level1-v1"
    arm = "M1-1024"
    base = src / "worktree/runs/train" / (src.name + "-" + arm)
    net, opt, cursor = initial(cfg)
    # Exercise the sealed state validator after a consumed but inactive batch.
    packet = dict(
        run="synthetic",
        config=cfg,
        version="v1",
        step=2,
        cursor=2,
        sampler=2,
        updates=1,
        schedule=state.schedule(cfg, 1),
        method=dict(presentations=32),
    )
    torch.save(packet, tmp / "legacy.pt")
    restored = torch.load(tmp / "legacy.pt", map_location="cpu", weights_only=True)
    state.verify_state(restored, "synthetic", cfg, 2, "v1")
    try:
        state.verify_state(
            restored, "synthetic", cfg | dict(method_id="wrong"), 2, "v1"
        )
    except ValueError:
        pass
    else:
        raise AssertionError("cross-method legacy resume")
    summary = []
    for n in (1, 2):
        sim = Simulation(recipe, plan)
        sim.run("synthetic", net, opt, cursor)
        assert absorb.WRAPPER == cfg["wrapper"]
        assert sim.pairs == [
            absorb.Policy(cfg).encode(
                sim, dict(problem="x" * (i + 1), verified_solution="demo")
            )
            for i in range(16)
        ]
        items = [(s.key, s.prompt, s.seed) for s in sim.items]
        assert [
            state.trajectory_key(None, cfg, n, sim.fp, j, x)
            for j, (_, x, _) in enumerate(items)
        ] == sim.bound["keys"]
        folder = tmp / "example/online" / f"step-{n:03}"
        folder.mkdir(parents=True)
        with (g.ROOT.parent / "train_slots.jsonl").open("a") as f:
            for j, (k, x, seed) in enumerate(items):
                print(
                    json.dumps(dict(step=n, slot=j, seed=seed, prompt_sha=digest(x))),
                    file=f,
                )
        # Force a compatible second-batch historical record to expose both policies.
        row = dict(keys=sim.bound["keys"])
        path = base / f"step-{n:03}.json"
        write(path, row)
        write(base / f"commit-{n:03}.json", dict(before=sim.fp, row=sha(path)))
        write(base / f"bound-{n:03}.json", sim.bound)
        claims, records = {}, {}
        for k, x, seed in items:
            claim = claims[k] = dict(
                step=n, seed=seed, prompt=digest(x), version=sim.fp
            )
            rec = records[k] = sim.delivery.evidence[len(records)]["sample"]
            write(base / "online" / folder.name / (k + ".claim"), claim)
            write(base / "online" / folder.name / (k + ".json"), rec)
        g.bind(cfg, n, sim.fp, sim.fp, items, folder)

        def history(*_):
            return dict(
                commit=read(base / f"commit-{n:03}.json"),
                row=row,
                row_sha=sha(path),
                bound=sim.bound,
                claims=claims,
                records=records,
            )

        shared = inputs.shared_answers(recipe, n, sim.fp, sim.bound, sim.items, history)
        assert shared == {p.stem: read(p) for p in folder.glob("*.json")}
        assert len(shared) == (128 if n == 1 or recipe.method == "isdpo" else 0)
        for j, (k, x, _) in enumerate(items):
            ev = sim.delivery.evidence[j]
            if not shared:
                write(folder / (k + ".json"), ev["sample"])
            if ev["raw"]:
                write(folder / (k + ".lp"), ev["raw"])
        jobs = sim.route.jobs
        assert jobs == g.jobs(cfg, sim.pairs, sim.delivery.answers, sim.tags)
        result, sources, _, count = raw.missing(
            [(None, Pipe(sim, i)) for i in range(4)],
            folder,
            sim.fp,
            n,
            jobs,
            sim.bound["keys"],
        )
        new = inputs.old_probabilities(jobs, sim.items, sim.delivery, n, sim.prefill)
        assert new == (result, {j: v["source"] for j, v in sources.items()})
        summary.append(dict(shared=len(shared), prefill=count, lp=digest(new)))
    return dict(steps=summary, level1=level1(recipe, worker))


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.manual_seed(42)
    torch.set_num_threads(1)
    # Independent log-softmax alignment check; the original CUDA RPC stays offline.
    z = torch.randn(6, 17, requires_grad=True)

    def logits(seq):
        assert not torch.is_grad_enabled() and seq == [4, 7, 1, 5, 11, 6]
        return z

    assert inputs.prefill_logprobs([4, 7, 1], [5, 11, 6, 3], logits) == [
        z.detach()[i].log_softmax(-1)[y].item() for i, y in enumerate([5, 11, 6, 3], 2)
    ]
    report = {}
    for method in I_METHODS:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "run").mkdir()
            report[method] = compare(*resolve(method), Path(tmp))
    assert not torch.cuda.is_initialized()
    print(json.dumps(report))
