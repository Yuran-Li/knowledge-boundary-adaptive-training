"""CPU counterexamples and recovery for optional scheduling changes."""

from pathlib import Path
import sys, os, json, tempfile, runpy, time, multiprocessing as mp
from types import SimpleNamespace as NS
import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.kbat.unified import balance, dynamic, hybrid, pipeline, telemetry as tm, launch
from src.kbat.unified.topology import ThreeFive
from src.kbat.unified.update import Update, strategy
from src.kbat.unified.state import State
from src.kbat.orchestration.state import adamw, checksum
from src.kbat.science.batch import Routing
from src.kbat.baseline import core
from src.kbat.baseline.evaluation import compile_inputs
from src.kbat.common import read, write, sha, digest
from src.kbat.evaluation.cache import Cache
from src.kbat.unified.trainer import Trainer
from research.scientific_config import resolve

here = Path(__file__).parent
fixture = NS(**runpy.run_path(str(here / "lifecycle.py")))
ref = NS(**runpy.run_path(str(here / "reference.py")))
reject = fixture.reject


def placement(m, policy):
    recipe, plan = resolve(m)
    net = ref.fx.Student()
    opt = adamw(list(net.parameters()), plan["recipe"])
    s = State.start(net, strategy(recipe).ema)
    pairs, ys, tags = ref.fx.inputs("uneven")
    ys = [y * (j // 8 % 5 + 1) for j, y in enumerate(ys)]
    route = Routing.bind(recipe, pairs, ys, tags)
    lp = ref.probabilities(route.jobs)
    op = Update(
        recipe, plan, net, opt, s, route, tags, lp, {j: "vllm_v1_raw" for j in lp}
    )
    costs = balance.estimates(route.jobs, ys, recipe)
    op.parts = balance.place(route.jobs, costs, policy)
    assert op.parts == balance.place(route.jobs, costs, policy)
    if policy == "original":
        assert op.parts == route.partitions(4)
    masks = {}

    def execute(parts, calc):
        with torch.random.fork_rng(devices=[]):
            rows = []
            for i, group in enumerate(parts):
                torch.set_rng_state(s.streams[i])
                slots = iter(j for j, *_ in group)

                def capture(mod, args, out):
                    if mod.training:
                        masks[next(slots)] = checksum(out != 0)

                hook = net.dropout.register_forward_hook(capture)
                rows.extend(calc(i, group))
                hook.remove()
                s.streams[i] = torch.get_rng_state()
            return rows

    op.apply(execute, lambda *_: True)
    assert sorted(masks) == list(route.denominators)
    return dict(
        masks=digest(masks),
        rng=checksum(s.streams),
        grad=checksum([p.grad for p in net.parameters()]),
        student=s.version,
        denom=digest(route.denominators),
        loads=[sum(len(y) for _, _, _, y, _ in g) for g in op.parts],
    )


def loads():
    out = {}
    for m in launch.METHODS:
        results = {k: placement(m, k) for k in balance.POLICIES}
        for k, row in results.items():
            base = results["original"]
            assert row["denom"] == base["denom"] and sum(row["loads"]) == sum(
                base["loads"]
            )
            row["changed"] = [
                s for s in ("masks", "rng", "grad", "student") if base[s] != row[s]
            ]
        assert any(
            "grad" in r["changed"] and "masks" in r["changed"] for r in results.values()
        )
        out[m] = results
    return out


def paired():
    from src.kbat.unified.paired import compare

    spec = dict(benchmarks={"toy": [2, 2]}, budgets=[4096, 8192])
    rows = [
        dict(
            bench="toy",
            budget=cap,
            arm=a,
            id=u,
            draw=j,
            seed=10 * u + j,
            correct=None if a == "b" and u == 1 else a == "a",
            eos=j == 1,
            parsed=True,
            truncated=j == 0,
            tokens=2,
        )
        for a in "abcd"
        for u in range(2)
        for cap in spec["budgets"]
        for j in range(2)
    ]
    out = compare(rows, spec)
    assert len(out["pairs"]) == 96
    assert out["pairs"][0]["n"] == 1 and out["pairs"][0]["pp"] == 100
    reject(compare, rows[:-1], spec)
    return len(out["pairs"])


def evaluate(d):
    data, pilot = compile_inputs(core.Q)
    records = {}
    for name in core.SUITES:
        jobs = [
            (digest(["weight", x]), x)
            for k, (_, _, x) in data.items()
            if name == "level2" or k in pilot
        ]
        expect = dict(jobs)
        for width in range(1, 9):
            q = dynamic.Queue(jobs, width)
            for i in range(width):
                q.fill(i)
            seen = {}
            while any(q.live):
                for i in reversed(range(width)):
                    for k in list(q.live[i])[: 1 + i]:
                        seen[k] = q.finish(i, k)
                        q.fill(i)
            assert seen == expect
            reject(q.finish, 0, k)
        assert len(expect) == (1480 if name == "level1" else 24048)
        records[name] = len(expect)
    k, x = jobs[0]
    cache = Cache.__new__(Cache)
    cache.path = d / "live.sqlite"
    cache.gemma = False
    cache.records = {}
    cache.conflicts = set()
    owner = "unified-99"
    cache.register([k], owner)
    assert not cache.claim(k, "other")
    cache.live = {k: ("inflight", owner, None)}
    packet = dict(
        key=k,
        request=digest(x),
        owner=owner,
        value=dict(token_ids=[151645], text="", finish_reason="stop", stop_reason=None),
    )
    write(d / owner / (k + ".json"), dict(packet=packet, sha=digest(packet)))
    assert dynamic.recover(cache, [(k, x)]) == 1 and not cache.claim(k, owner)
    reject(dynamic.recover, cache, [(k, x)])
    return records


def trace(d):
    assert tm.compile_times(
        ["Graph capturing took 8 seconds", "Triton compilation time: 3 ms"]
    ) == dict(graph=[8.0], triton=[0.003])
    for m in launch.METHODS:
        a, b, c = [d / (m + k) for k in "abc"]
        fixture.job(a, m).run(2)
        tm.enable(d / "trace")
        fixture.job(b, m).run(2)
        tm.enable(None)
        assert (
            read(a / "step-002/commit.json")["state"]
            == read(b / "step-002/commit.json")["state"]
        )
        fixture.job(c, m, ThreeFive()).run(1)
        fixture.job(c, m, ThreeFive()).run(2, True)
        reject(fixture.job(c, m).run, 2, True)

        def state(path):
            packet = torch.load(path / "step-002/state.pt", weights_only=True)
            del packet["identity"]
            return checksum(packet)

        assert state(a) == state(c)
    return len(next((d / "trace").glob("*.jsonl")).read_text().splitlines())


def overlap(d):
    class Rank:
        def __init__(self):
            self.pipe, self.other = mp.Pipe()

        def result(self, *args):
            assert self.pipe.recv() == args

    ranks = [Rank() for i in range(4)]
    groups = {c: list(range(i, 128, 4)) for i, c in enumerate(ranks)}
    got = []
    for c in reversed(ranks):
        c.other.send(("generate", 1, "actor"))
    pipeline.complete(
        ranks, groups, d, 1, "actor", lambda root, n, jobs, q: got.extend(jobs)
    )
    assert sorted(got) == list(range(128))

    def fault(*a):
        raise ValueError("worker failure")

    ranks[0].other.send(("generate", 1, "actor"))
    reject(pipeline.complete, ranks[:1], groups, d, 1, "actor", fault)
    for c in ranks:
        c.pipe.close()
        c.other.close()


def cycle():
    b = hybrid.Budget()
    reject(b.fit, b.train, b.engine)
    c = hybrid.Cycle(b, "v0", "opt0")
    for n in range(1, 65):
        reject(c.begin, {}, 0)
        c.begin({i: (n, c.actor) for i in range(8)}, 1024)
        reject(c.release, range(127), 0, 0)
        reject(c.release, range(128), 1, 0)
        c.release(range(128), 0, 0)
        reject(c.wake_train, b.engine, c.optimizer)
        c.wake_train(2048, c.optimizer)
        reject(c.commit, {}, "v", "o", True)
        c.commit(dict.fromkeys(range(8), n), f"v{n}", f"opt{n}", True)
    return c.cursor


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as name:
        d = Path(name)
        overlap(d)
        out = dict(
            paired=paired(),
            hybrid=cycle(),
            events=trace(d),
            placement=loads(),
            evaluation=evaluate(d),
        )
        assert not torch.cuda.is_initialized()
        print(
            json.dumps(
                out
                | dict(cpu_seconds=time.monotonic() - start, gpu="GPU_RUNTIME_PENDING")
            )
        )
