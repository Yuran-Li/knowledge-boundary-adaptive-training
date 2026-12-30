"""Cross-check five method sequences against externally captured clean and Phase 4 observations."""

import sys, os, torch, hashlib, json, runpy, types
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from src.kbat.common import digest, read, lines
from src.kbat.science.batch import Routing
from src.kbat.orchestration.interfaces import logical_ranks
from src.kbat.orchestration.state import adamw
from src.kbat.unified.update import Update, strategy
from src.kbat.unified.state import State
from src.kbat.baseline import core, loader
from research.scientific_config import resolve
from src.kbat.isdpo import inputs
from src.kbat.unified.evaluation import requests, handoff
from src.kbat.unified.state import identity

ref = types.SimpleNamespace(**runpy.run_path(str(here / "reference.py")))
routes = runpy.run_path(str(here.parent / "numerical/static_diff.py"))["routes"]


def compare():
    pins = read(here / "per_step.json")
    original = read(here / "pins.json")
    old = read(here.parent / "regression/production.json")
    results = {}
    for m in ref.methods:
        recipe, plan = resolve(m)
        cfg = plan["recipe"]
        assert (
            digest(plan) == old[m]["config"]
            and recipe.scientific_id == old[m]["scientific_id"]
        )
        assert routes(recipe) == old[m]["routes"]
        torch.manual_seed(42)
        net = ref.fx.Student()
        opt = adamw(list(net.parameters()), cfg)
        state = State.start(net, strategy(recipe).ema)
        state.version = "start"
        hashes = []
        snapshots = []
        for i, name in enumerate(ref.cases):
            net.events.clear()
            pairs, ys, tags = ref.fx.inputs(name)
            route = Routing.bind(recipe, pairs, ys, tags)
            lp = ref.probabilities(route.jobs)
            op = Update(
                recipe,
                plan,
                net,
                opt,
                state,
                route,
                tags,
                lp,
                {j: "vllm_v1_raw" for j in lp},
            )
            report, reduced = op.apply(logical_ranks, lambda *_: True)
            x = ref.fx.witness(net, opt, state.ema, report, *reduced)
            norm = json.loads(json.dumps(x, allow_nan=False))
            h = hashlib.sha256(json.dumps(norm, sort_keys=True).encode()).hexdigest()
            if h != pins[m][i]:
                print(json.dumps(norm), file=sys.stderr)
                raise AssertionError((m, name, h))
            hashes.append(h)
            snapshots.append(norm)
        # Earliest capture shared the event list between batches. Verify both
        # formats, including independent per-batch events above.
        for i, obs in enumerate(snapshots):
            old_shape = obs | dict(events=snapshots[-1]["events"])
            assert (
                hashlib.sha256(
                    json.dumps(old_shape, sort_keys=True).encode()
                ).hexdigest()
                == original[m][i]
            )
        results[m] = dict(
            config=digest(plan),
            method_id=recipe.method_id,
            routes=65536,
            steps=hashes,
            updates=state.updates,
        )
    return results


def bindings():
    tok = core.tokenizer(core.Q)
    roster = list(lines(core.asset(core.Q + "/train_slots.jsonl")))
    _, plan = resolve("m1")
    cfg = plan["recipe"]
    rows, order, _ = loader.dataset(cfg)
    assert len(roster) == 8192 and digest(order) == plan["order"]
    for n, b in enumerate(order, 1):
        pairs = [core.prompt_pair(tok, core.Q, cfg, rows[i]) for i in b["index"]]
        for j, item in enumerate(inputs.slots(cfg, pairs, n, "fixed")):
            r = roster[(n - 1) * 128 + j]
            assert (n, j, item.seed, digest(item.prompt), b["ids"][j // 8]) == (
                r["step"],
                r["slot"],
                r["seed"],
                r["prompt_sha"],
                r["id"],
            )
    from src.kbat.baseline.evaluation import compile_inputs

    data = compile_inputs(core.Q)
    state = types.SimpleNamespace(version="synthetic", cursor=64, updates=51)
    checks = {}
    for m in ref.methods:
        _, p = resolve(m)
        assert p["order"] == digest(order)
        ident = identity("test", p, "fixture", {"adapter": "test"})
        for suite in ("level1", "level2"):
            manifest = handoff(p, ident, state, "head", suite)
            tasks = requests(manifest, data)
            assert len(tasks) == (1480 if suite == "level1" else 24048)
            assert all(t["budgets"] == [4096, 8192] for t in tasks)
            h = digest([t["key"] for t in tasks])
            assert checks.setdefault(suite, h) == h
    return dict(slots=len(roster), order=digest(order), evaluation=checks)


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    print(
        json.dumps(
            dict(methods=compare(), contracts=bindings(), gpu="GPU_RUNTIME_PENDING")
        )
    )
