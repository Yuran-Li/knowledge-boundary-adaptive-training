"""Targeted CPU checks for scheduling, slot publication and global weighting."""

import os
import runpy
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from research.scientific_config import resolve
from src.kbat.common import sha, write
from src.kbat.handoff import WEIGHT
from src.kbat.isdpo import inputs
from src.kbat.orchestration.interfaces import Rollout
from src.kbat.orchestration.state import adamw, checksum
from src.kbat.science.batch import Routing
from src.kbat.unified import balance, launch, workers
from src.kbat.unified.device import Device
from src.kbat.unified.offline import Offline
from src.kbat.unified.state import Journal, State, cpu_streams
from src.kbat.unified.update import Update, strategy

ref = NS(**runpy.run_path(str(here / "reference.py")))
fixture = NS(**runpy.run_path(str(here / "lifecycle.py")))


def assignment():
    recipe, _ = resolve("m1")
    pairs, ys, tags = ref.fx.inputs("joint")
    ys[0] = [4] * 8192
    route = Routing.bind(recipe, pairs, ys, tags)
    assert list(route.denominators) == [0, 1, *range(8, 16)]
    costs = balance.estimates(route.jobs, ys, recipe)
    assert costs["effective"][:2] == [8194, 20]
    assert costs["length"][0] > costs["effective"][0]
    assert all(not sum(seq[2:]) for seq in costs.values())
    assert balance.place(route.jobs, costs, "original") == route.partitions(4)
    for width in (1, 2, 4, 8):
        parts = balance.place(route.jobs, costs, "weighted", width=width)
        assert parts == balance.place(route.jobs, costs, "weighted", width=width)
        assert len(parts) == width and sum(bool(p) for p in parts) == min(width, 2)
        assert sorted(job for p in parts for job in p) == route.jobs
        assert sum(len({j // 8 for j, *_ in p}) for p in parts) == 2
        assert balance.place([], {}, "original", width=width) == [[]] * width
        assert balance.place([], costs, "weighted", width=width) == [[]] * width
    fixture.reject(lambda: balance.place([], {}, "original", width=0))


def update(method, policy, *, fixed_masks, width=4):
    recipe, plan = resolve(method)
    net = ref.fx.Student()
    opt = adamw(list(net.parameters()), plan["recipe"])
    state = State.start(net, strategy(recipe).ema, cpu_streams(width))
    pairs, ys, _ = ref.fx.inputs("uneven")
    tags = list(
        (
            "10UUUUUU" "1100UU0U" "11111111" "001F0000" "00000000" "10U0111U" "1UUUUUUU"
        ).ljust(128, "U")
    )
    ys = [y * (1 + j % 3) for j, y in enumerate(ys)]
    ys[0] = ys[32] = [4] * 259  # exercise multi-chunk answers on both branches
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
        width=width,
    )
    if policy != "original":
        costs = balance.estimates(route.jobs, ys, recipe)
        op.parts = balance.place(route.jobs, costs, policy, width=width)
    # Derive divisors directly from the raw tags and active group decisions.
    counts = {0: 2, 1: 5, 5: 6}
    if method != "grpo":
        counts[4] = 8
    expected = {
        j: len(counts) * counts[j // 8]
        for j, t in enumerate(tags)
        if j // 8 in counts and t in "01"
    }
    assert route.denominators == expected

    def run(part, fn):
        slots = iter(j for j, *_ in part)

        def seed(module, _):
            if module.training:
                # Diagnostic only. Couple masks by slot to isolate gradient scaling.
                torch.default_generator.manual_seed(42 + next(slots))

        hook = net.dropout.register_forward_pre_hook(seed) if fixed_masks else None
        try:
            return fn()
        finally:
            if hook:
                hook.remove()

    def execute(parts, calc):
        rows = []
        for i, part in enumerate(parts):
            torch.set_rng_state(state.streams[i])
            rows.extend(run(part, lambda: calc(i, part)))
            state.streams[i] = torch.get_rng_state()
        return rows

    with torch.random.fork_rng(devices=[]):
        if fixed_masks:
            # Independent unit-divisor derivative, before entropy rescaling or clip.
            op.route = NS(denominators=dict.fromkeys(expected, 1))
            run(route.jobs, lambda: op.policy.calculate(op, route.jobs))
            unit = op.grads[list(expected)].clone()
            op.route = route
        report, (_, _, mean) = op.apply(execute, lambda *_: True)
        grads = op.grads[list(expected)]
        if fixed_masks:
            torch.testing.assert_close(
                grads, unit / torch.tensor(list(expected.values()))[:, None]
            )
    if "rank_count" in report:
        assert report.pop("rank_count") == width
    return checksum(
        [
            grads,
            mean,
            report,
            [p.grad for p in op.ps],
            state.ema,
            state.version,
            opt.state_dict(),
        ]
    )


def generation(root, width=4):
    """Exercise actual claims, sampling and raw LP serialization with a CPU double."""
    _, plan = resolve("isdpo-kbat")
    pairs = [([1] * (120 + i % 2), []) for i in range(16)]
    items = inputs.slots(plan["recipe"], pairs, 2, "actor")
    missing = dict(enumerate(items))
    ids = list(range(16))
    strata = dict(enumerate(["all_correct", "mixed", "zero", "zero"] * 4))
    order = balance.dispatch(missing, ids, strata)
    assert order[:8] == list(range(24, 32))
    assert balance.dispatch(missing, ids, {}) == list(missing)
    subset = {j: missing[j] for j in [7, 11, 25]}
    assert balance.dispatch(subset, ids, strata) == [25, 11, 7]
    assert balance.dispatch({}, ids, strata) == []
    seen, claims = [], {}
    write(root / WEIGHT, "fixture")
    fp = sha(root / WEIGHT)

    def generate(prompts, params, lora_request, use_tqdm):
        assert lora_request == 2 and not use_tqdm
        outputs = []
        for prompt, p in zip(prompts, params, strict=True):
            assert p == dict(
                temperature=1.0,
                top_p=0.95,
                top_k=20,
                seed=p["seed"],
                max_tokens=8192,
                logprobs=0,
            )
            tokens = [p["seed"] - items[0].seed, 151645]
            y = NS(
                token_ids=tokens,
                finish_reason="stop",
                stop_reason=None,
                logprobs=[{t: NS(logprob=-1.0)} for t in tokens],
            )
            outputs.append(NS(**prompt, outputs=[y]))
        return outputs

    llm = NS(generate=generate, llm_engine=NS(list_loras=lambda: [2]))

    class Child:
        def __init__(self, i):
            self.pipe, self.i = self, i

        def send(self, msg):
            kind, step, adapter, path, group = msg
            assert (kind, step, adapter, path) == ("generate", 2, fp, root)
            assert [j for j, _ in group] == [j for j in order if j % width == self.i]
            for j, x in group:
                claim = x.key + ".claim"
                assert claims[claim] == sha(path / claim)
                assert x == items[j] and j not in seen
                seen.append(j)
            workers.sample(llm, dict, 2, path, step, adapter, group, True)

        def result(self, *args):
            assert args == ("generate", 2, fp)

    svc = Device(
        NS(store=root, reuse_only=False),
        [],
        True,
        dict(pipeline=False, rollout_order="length"),
    )
    svc.ledger = NS(begin=lambda kind, files: claims.update(files))
    svc.batch, svc.strata = dict(ids=ids), strata
    svc.path, svc.step, svc.fp, svc.behavior_version = root, 2, fp, "actor"
    svc.roll = [Child(i) for i in range(width)]
    fresh = svc.generate(2, fp, missing)
    answers = [v["sample"]["record"]["token_ids"] for v in fresh.values()]
    assert answers == [[j, 151645] for j in range(128)]
    delivery = Rollout(fp, answers, fresh)
    inputs.validate_rollout(items, delivery, 2, fp, {})
    jobs = [(j, x.prompt, [], answers[j], "SDPO") for j, x in missing.items()]
    lp, _ = inputs.old_probabilities(jobs, items, delivery, 2, None)
    assert list(lp) == list(missing) and all(r == [-1.0, -1.0] for r in lp.values())
    assert sorted(seen) == list(missing) and len(claims) == len(missing)
    assert svc.generate(2, fp, missing) == fresh  # no resubmission
    fixture.reject(svc.generate, 2, "stale", missing)
    (root / (items[0].key + ".json")).unlink()
    fixture.reject(svc.generate, 2, fp, missing)


def recovery(root):
    args = NS(
        run="test",
        platform="lab",
        suite="level1",
        wave=16,
        telemetry=False,
        host=False,
        pipeline=False,
        placement="original",
        through=2,
    )
    default = launch.plan(args, "unit", "m1")["identity"]
    assert "rollout_order" not in default["runtime"]
    keys = set()
    for args.placement in ("original", "weighted"):
        for args.rollout_order in balance.ROLLOUT_ORDERS:
            other = launch.plan(args, "unit", "m1")["identity"]
            assert default["research_identity"] == other["research_identity"]
            if (args.placement, args.rollout_order) == ("original", "original"):
                assert default == other
            keys.add(other["runtime_identity"])
    assert len(keys) == 4

    def job(path, order="length"):
        svc = Offline()
        svc.profile = dict(svc.profile, placement="weighted", rollout_order=order)
        return fixture.job(root / path, "m1", svc)

    a = job("direct")
    assert a.run(3)["updates"] == 2  # step three has no active rank
    job("split").run(1)
    fixture.reject(job("split", "original").run, 2, True)
    b = job("split")
    assert b.run(3, True)["updates"] == 2
    # State.capture normalizes history through canonical JSON before sealing.
    with Journal(root / "direct", a.ident) as lhs, Journal(
        root / "split", b.ident
    ) as rhs:
        assert checksum(lhs.load(True)) == checksum(rhs.load(True))


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    assignment()
    for name in launch.METHODS:
        assert update(name, "weighted", fixed_masks=True) == update(
            name, "original", fixed_masks=True
        )
        print(name, "same coupled-mask gradients, optimizer, EMA and update")
    assert update("m1", "original", fixed_masks=False) != update(
        "m1", "weighted", fixed_masks=False
    )
    print("native rank RNG drift reproduced")
    with tempfile.TemporaryDirectory() as tmp:
        generation(Path(tmp))
        recovery(Path(tmp))
    print("dispatch, LP, claims, identity and resume PASS")
