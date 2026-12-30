"""Check file boundaries, dataset binding, actor output and resume without any GPU calls."""

import sys, tempfile, runpy, os, torch
from types import SimpleNamespace as NS
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from src.kbat.unified import replica, workers, launch, device
from src.kbat.common import digest, read, write, sha, lines
from src.kbat.baseline import core, loader
from src.kbat.isdpo.inputs import slots
from research.scientific_config import resolve
from src.kbat.handoff import WEIGHT

fixture = NS(**runpy.run_path(str(Path(__file__).with_name("lifecycle.py"))))


def test(d):
    a = d / "a"
    b = d / "backup"
    c = d / "restore"
    for n in (1, 2):
        fixture.job(a, "isdpo").run(n, n > 1)
        m = read(a / "recovery.json")
        replica.replicate(a, b, m)
        assert read(b / "index.json")["manifest"] == m
    assert replica.restore(b, c) == m
    assert fixture.job(c, "isdpo").run(3, True)["cursor"] == 3
    with (b / "step-001/state.pt").open("ab") as f:
        f.write(b"x")
    fixture.reject(replica.restore, b, d / "reject")
    tok = core.tokenizer(core.Q)
    for method in launch.METHODS:
        recipe, p = resolve(method)
        svc = device.Device(NS(store=d), [], None, {})
        svc.cfg = p["recipe"]
        svc.rows, svc.order, _ = loader.dataset(svc.cfg)
        svc.tok = tok
        svc.roster = list(lines(core.asset(core.Q + "/train_slots.jsonl")))
        for n in (1, 64):
            batch, pairs, roster = svc.read_batch(n)
            items = slots(svc.cfg, pairs, n, "fixture")
            assert all(
                (digest(s.prompt), s.seed) == (r["prompt_sha"], r["seed"])
                for s, r in zip(items, roster, strict=True)
            )
    slot = items[0]

    def generate(prompts, params, **kw):
        assert vars(params[0]) == dict(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=slot.seed,
            max_tokens=8192,
            logprobs=0,
        )
        y = NS(
            token_ids=[151645],
            finish_reason="stop",
            stop_reason=None,
            logprobs=[{151645: NS(logprob=-5.0)}],
        )
        return [NS(outputs=[y], prompt_token_ids=slot.prompt)]

    engine = NS(generate=generate, llm_engine=NS(list_loras=lambda: [64]))
    write(d / WEIGHT, "dummy")
    workers.sample(engine, NS, None, d, 64, sha(d / WEIGHT), [(0, slot)], True)
    assert read(d / (slot.key + ".lp"))["lp"] == [-5.0]
    assert read(d / (slot.key + ".json"))["record"]["seed"] == slot.seed


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
    if len(sys.argv) > 1:
        for method, x in zip(("isdpo", "isdpo-kbat"), sys.argv[1:], strict=True):
            launch.verify_layer(Path(x).resolve(), method)
    assert not torch.cuda.is_initialized()
    print("CPU_PASS")
