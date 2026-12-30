"""Exercise the opt-in interface with a synthetic service, including pause and restore."""

import sys, os, multiprocessing, random, json
from pathlib import Path
import torch
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.kbat.orchestration.simulation import Simulation, initial
from src.kbat.orchestration.state import Cursor, identity, checksum
from src.kbat.isdpo import evaluation, inputs
from src.kbat.science.recipes import I_METHODS
from src.kbat.common import digest


def child():
    from src.kbat.isdpo import step
    from src.kbat import methods

    assert not any(
        k.split(".")[0] in ("portable", "vllm", "paramiko")
        or k
        in (
            "research.deploy",
            "research.control",
            "research.isdpo.build",
            "src.kbat.baseline.runtime",
        )
        for k in sys.modules
    )
    assert not torch.cuda.is_initialized()


def reject(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise AssertionError("accepted invalid input")


def simulate(recipe, plan, split):
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    cfg = plan["recipe"]
    source = "synthetic-cpu-v1"
    expected = identity(recipe, source)
    net, opt, cursor = initial(cfg)
    for n in range(1, 6):
        runtime = Simulation(recipe, plan, skip=n == 3)
        random.random()
        np.random.random()
        gate = runtime.run(source, net, opt, cursor)
        packet = runtime.packet
        assert len(runtime.lookups) == (
            1 if n == 1 else 3 if recipe.method == "isdpo" else 0
        )
        assert runtime.items[0].seed == 100000 + 128 * (n - 1)
        assert gate["prefilled"] == (8 if n == 1 else 0)
        assert cursor.updates == n - (n >= 3)
        assert gate["N"] == (0 if n == 3 else 2)
        assert (
            not cursor.ema.requires_grad
            and cursor.ema.data_ptr() != net.adapter.data_ptr()
        )
        assert packet["state"]["ema"].data_ptr() != cursor.ema.data_ptr()
        if n == 1:
            original = runtime.reuse(1, "M1-1024")
            original["claims"][runtime.items[0].key]["seed"] += 1
            reject(
                inputs.shared_answers,
                recipe,
                1,
                runtime.fp,
                runtime.bound,
                runtime.items,
                lambda *_: original,
            )
            runtime.delivery.evidence[8]["claimed"] = True
        if n == 2:
            runtime.delivery.evidence[8]["raw"] = None
        if n <= 2:
            reject(
                inputs.old_probabilities,
                runtime.route.jobs,
                runtime.items,
                runtime.delivery,
                n,
                runtime.prefill,
            )
            forged = runtime.route.receipt()
            forged["masks"][0][0] = False
            reject(runtime.route.verify, forged)
        if n == split:
            net, opt, _ = initial(cfg)
            for k in ("backend", "source", "method", "method_id", "scientific_id"):
                reject(
                    Cursor.restore,
                    packet,
                    expected | {k: "legacy_dynamic"},
                    net,
                    opt,
                    cfg,
                )
            reject(
                Cursor.restore, {"step": 1, "ema": cursor.ema}, expected, net, opt, cfg
            )
            reject(
                Cursor.restore,
                packet | dict(checksum="broken"),
                expected,
                net,
                opt,
                cfg,
            )
            torch.rand(10)
            random.random()
            np.random.random()
            cursor = Cursor.restore(packet, expected, net, opt, cfg)
            assert checksum(cursor.snapshot(expected, net, opt, cfg)) == checksum(
                packet
            )
    return packet["checksum"]


def main():
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(1)
    p = multiprocessing.get_context("spawn").Process(target=child)
    p.start()
    p.join(60)
    assert p.exitcode == 0
    from research.scientific_config import resolve, provenance

    results = {}
    for m in ("grpo", "m1", "m1-f", *I_METHODS):
        recipe, plan = resolve(m)
        fields = list(provenance(plan))
        assert len({v["path"] for v in fields}) == len(fields)
        if m not in I_METHODS:
            continue
        a = simulate(recipe, plan, None)
        assert a == simulate(recipe, plan, 3)
        results[m] = a

        class Refuse(Simulation):
            def acknowledge(self, *args):
                return False

        net, opt, cursor = initial(plan["recipe"])
        before = net.adapter.detach().clone()
        reject(Refuse(recipe, plan).run, "abort", net, opt, cursor)
        assert not cursor.history and not opt.state and torch.equal(before, net.adapter)
    assert not torch.cuda.is_initialized()
    print(json.dumps(results))


if __name__ == "__main__":
    main()
