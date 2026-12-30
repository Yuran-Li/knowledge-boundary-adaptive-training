"""CPU-only exact comparison to the independent 7e53bc6 process, with no bless mode."""

from pathlib import Path
from types import SimpleNamespace
import sys, json, runpy, os, itertools, hashlib
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from research.scientific_config import resolve
from src.kbat.common import digest
from src.kbat.router_b import divisors
from src.kbat.isdpo.step import update
from src.kbat.isdpo.objective import flat
from src.kbat.orchestration.state import Cursor, adamw

directory = root / "tests/regression"
fixtures = SimpleNamespace(**runpy.run_path(str(directory / "fixtures.py")))


def routes(recipe):
    h = hashlib.sha256()
    for rewards in itertools.product("10UF", repeat=8):
        p = recipe.route(rewards)
        jobs = [(j,) for j, keep in enumerate(p.mask) if keep]
        h.update(repr((tuple(p), divisors(jobs))).encode())
    return h.hexdigest()


def observe(plan, name):
    torch.manual_seed(42)
    net = fixtures.Student()
    params = list(net.parameters())
    opt = adamw(params, plan["recipe"])
    cursor = Cursor("v0", flat(params).flip(0) + 0.3)
    pairs, ys, tags = fixtures.inputs(name)
    lp = {
        j: [-8.0 if j % 2 else -5.0] * len(y)
        for j, y in enumerate(ys)
        if tags[8 * (j // 8) : 8 * (j // 8 + 1)] == ["0"] * 8
    }
    gate, reduced = update(
        plan, net, opt, cursor, pairs, ys, tags, lp, {j: "vllm_v1_raw" for j in lp}
    )
    return fixtures.witness(net, opt, cursor.ema, gate, *reduced)


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    expected = json.loads((directory / "production.json").read_text())
    results = {}
    for m, old in expected.items():
        recipe, plan = resolve(m)
        entry = results[m] = dict(
            config=digest(plan),
            scientific_id=recipe.scientific_id,
            routes=routes(recipe),
        )
        if "batches" in old:
            entry["batches"] = {}
            for name in fixtures.CASES:
                # The independent process exported JSON. Normalize integer slot keys
                # to the same JSON strings before sorting, without rounding values.
                observation = json.loads(
                    json.dumps(observe(plan, name), allow_nan=False)
                )
                entry["batches"][name] = hashlib.sha256(
                    json.dumps(observation, sort_keys=True).encode()
                ).hexdigest()
                if entry["batches"][name] != old["batches"][name]:
                    print(json.dumps(observation, sort_keys=True), file=sys.stderr)
                    raise AssertionError((m, name, "CPU mismatch"))
        assert entry == old, m
    assert not torch.cuda.is_initialized()
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
