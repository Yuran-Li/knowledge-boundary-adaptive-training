"""Offline tests. Real inputs are hashed/tokenized, never answered or graded."""

import os, sys, math, shutil
from pathlib import Path
from collections import Counter
from src.kbat.common import read, write, check, js
from src.kbat.baseline.core import (
    cfg,
    Q,
    G,
    MODELS,
    METHODS,
    private,
    recipe,
    integrity,
    tokenizer,
)
from src.kbat.baseline.loader import dataset
from src.kbat.baseline.models import consume, export
from src.kbat.baseline.routing import decision, jobs, divisors
from src.kbat.baseline.state import schedule
from src.kbat.baseline.replay import replay, check_data, ACTIONS
from src.kbat.baseline.prefix import prefix
from src.kbat.baseline.evaluation import lookup, score_identity, view_key
from src.kbat.evaluation.protocol import generation
from src.kbat.evaluation.cache import Cache


def numerical():
    import torch
    import frozen1024 as original
    from src.kbat.baseline.loss import bounded_kl, policy_loss
    from src.kbat.objectives import aligned, aggregate

    torch.set_num_threads(1)
    torch.manual_seed(42)
    tol = 3e-6
    errors = Counter()

    def compare(label, x, y):
        value = (x.double() - y.double()).abs().max().item()
        check(math.isfinite(value) and value <= tol, label)
        errors[label] = max(value, errors[label])

    z = (torch.randn(11, 173) * 2.2).requires_grad_()
    t = (torch.randn_like(z) * 2.3).requires_grad_()
    for forward, old in enumerate(
        (original.bounded_reverse_kl, original.bounded_forward_kl)
    ):
        stats = []
        actual = bounded_kl(z, t, forward, stats=stats)
        expected = old(z, t)
        idx = t.detach().argsort(descending=True)[:, :128]
        a, b = [v.double().gather(1, idx).log_softmax(1) for v in (z, t.detach())]
        l, r = (b, a) if forward else (a, b)
        terms = l.exp() * (l - r)
        check(
            terms.min() < 0 and (terms > 0.06).any() and stats[0][1] > 0, "signed cap"
        )
        ref = torch.where(terms > 0.06, 0.06, terms).sum(1)
        for label, x in [("production", expected), ("reference", ref)]:
            compare(label + "_KL", actual, x)

            def reduce(v):
                return (v[:3].mean() + v[3:10].mean()) / 2

            compare(label + "_weighted", reduce(actual), reduce(x))

            def grad(v):
                return torch.autograd.grad(reduce(v), z, retain_graph=True)[0]

            compare(label + "_gradient", grad(actual), grad(x))
            check(
                not grad(actual)[10].count_nonzero() and t.grad is None,
                "padding/teacher",
            )
    for m in range(2, 9):
        rewards = ["1"] + ["0"] * (m - 1) + ["U"] * (8 - m)
        choice = decision(rewards, "M1-1024")
        check(
            choice.action == "GRPO"
            and sum(choice.mask) == m
            and choice.direction == "",
            "mixed",
        )
        adv = torch.tensor(choice.advantage[:m])
        r = torch.tensor([1.0] + [0.0] * (m - 1))
        compare("sample_std", adv, (r - r.mean()) / (r.std(correction=1) + 1e-6))
        logits = torch.randn(m, 17, requires_grad=True)
        lp = logits.log_softmax(-1)[:, 0]
        old = (lp.detach() - torch.linspace(-1, 1.8, m)).requires_grad_()
        ref = (lp.detach() + torch.linspace(-1, 1, m)).requires_grad_()
        pg, kl = policy_loss(lp, old, ref, adv)
        prior = original.grpo(lp, old, ref, adv)
        ratio = (lp.double() - old.detach()).exp()
        clipped = torch.where(adv < 0, ratio.clamp(0.8, 3), ratio.clamp_max(1.2))
        d = ref.detach().double() - lp.double()
        independent = (-adv * clipped, d.exp() - d - 1)
        for reference in (prior, independent):
            compare("policy", pg, reference[0])
            compare("reference_KL", kl, reference[1])
            v = (pg + 0.001 * kl).mean()
            w = (reference[0] + 0.001 * reference[1]).mean()
            compare("policy_total", v, w)
            compare(
                "policy_gradient",
                torch.autograd.grad(v, logits, retain_graph=True)[0],
                torch.autograd.grad(w, logits, retain_graph=True)[0],
            )
        check(
            torch.autograd.grad(v, (old, ref), allow_unused=True) == (None, None),
            "detached policy",
        )
    cfg0 = recipe(G, "grpo")[0]
    for y, a in [
        ([0] * 7 + ["U"], "SKIP_UNRESOLVED"),
        ([1] * 7 + ["U"], "SKIP_UNRESOLVED"),
        ([1, 0] + ["F"] * 6, "SKIP_SCORER_ERROR"),
        ([0] * 8, "SKIP_ZERO"),
        ([1] * 8, "SKIP_ALL_CORRECT"),
    ]:
        check(decision(y, cfg0["arm"]).action == a, "skip semantics")
    off = jobs(cfg0, [(1, 99)] * 16, [0] * 128, [1] * 128)
    check(
        not off
        and not divisors(off)
        and schedule(cfg0, 39) == schedule(cfg0, 39 + int(bool(off))),
        "empty batch",
    )
    use = jobs(
        cfg0,
        [(1, 99)] * 16,
        [0] * 128,
        ([1, 0] + ["U"] * 6) + [1] + [0] * 7 + [1] * 112,
    )
    check(
        all(x == h for _, x, h, _, _ in use) and set(divisors(use).values()) == {4, 16},
        "question weights",
    )
    rank = [torch.zeros(3) for _ in range(4)]
    for j, *_ in use:
        rank[j // 8 % 4] += torch.ones(3) / divisors(use)[j]
    param = torch.nn.Parameter(torch.zeros(3))
    aggregate(rank, [param])
    compare("empty_rank_reduction", param.grad, torch.ones(3))
    check(
        not rank[-1].count_nonzero()
        and aligned(torch.arange(9)[:, None], 4, 5).flatten().tolist()
        == [3, 4, 5, 6, 7],
        "causal mask",
    )
    return dict(
        tolerance=tol,
        max_error=dict(errors),
        original="tests/frozen1024.py",
        independent="float64",
        device="cpu",
    )


def faults(folder, docs):
    n = 0

    def rejects(fn):
        nonlocal n
        try:
            fn()
        except (ValueError, FileNotFoundError, AssertionError, KeyError):
            n += 1
            return
        raise AssertionError("unexpected acceptance")

    c = cfg("common")
    tiny = folder / "quarantine"
    sub = Path("data/train") / c["dataset"]
    (tiny / sub).mkdir(parents=True)
    for name in ("manifest.json", "order.json", "train.jsonl", "answers.jsonl"):
        shutil.copyfile(private() / sub / name, tiny / sub / name)
    p = tiny / sub / "order.json"
    order = read(p)
    order.reverse()
    write(p, order)
    rejects(lambda: dataset(c, tiny))
    shutil.copyfile(private() / sub / "order.json", p)
    p = tiny / sub / "manifest.json"
    doc = read(p)
    doc["files"]["answers.jsonl"] = "a" * 64
    write(p, doc)
    rejects(lambda: dataset(c, tiny))
    src = docs[Q]["m1"]
    m = read(src)
    bad = src.with_name("bad.json")
    for change in [
        dict(template="wrong"),
        dict(adapter="./absent"),
        dict(base=cfg(G)["base"]),
        dict(method_id="M1-512"),
        dict(weight_id="0" * 64),
        dict(adapter=read(docs[Q]["grpo"])["adapter"]),
        dict(baseline=m["baseline"] | {"updates": 63}),
    ]:
        write(bad, m | change)
        rejects(lambda: consume(bad, False))
    rejects(lambda: decision([0] * 7, "M1-1024"))
    rejects(lambda: recipe(Q, "m1-512"))
    rejects(lambda: recipe("bad-model", "grpo"))
    check(
        all(set(r) == {"id", "problem"} for r in dataset(recipe(Q, "grpo")[0])[0]),
        "privileged solution leak",
    )
    for model, stop in [(Q, 151645), (G, 106)]:
        tok = tokenizer(model)
        check(
            prefix(model, tok, [42] * 4095 + [stop, 42], 4096)[1]
            and not prefix(model, tok, [42] * 4096 + [stop], 4096)[1],
            "boundary EOS",
        )
        check(
            prefix(model, tok, [42] * 4096 + [stop], 4096)
            == prefix(model, tok, [42] * 4096, 4096),
            "lookahead",
        )
    model = dict(weight_id="one")
    x = dict(seed=42, cap=8192, prompt_token_ids=[1], slot="slot", protocol="A")
    k = generation(model, x)
    check(
        k != generation(model, x | dict(protocol="B"))
        and k != generation(dict(weight_id="two"), x),
        "incompatible generation",
    )
    r = dict(
        key=k, output="a", ids_sha="b", budget=4096, tokens=4096, eos=False, held=False
    )
    v = view_key(r)
    check(
        v != view_key(r | dict(eos=True))
        and score_identity(v, 1, "A") != score_identity(v, 1, "B")
        and score_identity(v, 1, "A") != score_identity(v, 2, "A"),
        "view score binding",
    )
    slots = {k: {cap: dict(rule="A", row={}) for cap in (4096, 8192)}}
    check(
        lookup([k, "lost"], slots, "A")[:2] == (["lost"], [])
        and lookup([k], slots, "B")[:2] == ([], [(k, 4096), (k, 8192)]),
        "one gap and changed scorer",
    )
    d = folder / "restart"
    db = Cache(d)
    check(db.claim(k, "job") and not Cache(d).claim(k, "other"), "inflight restart")
    db.finish(k, "job", dict(token_ids=[42, 151645], finish_reason="stop"), 8192)
    check(
        not Cache(d).claim(k, "other") and Cache(d).live[k][0] == "done",
        "completed restart",
    )
    return dict(rejected=n, cache="PASS", prefix="PASS", restart="PASS")


def main(folder):
    check(not os.environ["CUDA_VISIBLE_DEVICES"] and __debug__, "CPU isolation")
    lock = integrity()
    data = check_data()
    refs = {}
    reports = {}
    expected = {
        Q: [
            [171, 433, 400, 0, 9, 11, 64],
            [184, 434, 390, 0, 9, 7, 64],
            [0, 439, 392, 177, 9, 7, 64],
        ],
        G: [
            [487, 303, 223, 0, 4, 7, 64],
            [481, 311, 222, 0, 4, 6, 64],
            [0, 308, 225, 485, 4, 2, 63],
        ],
    }
    for model in MODELS:
        refs[model] = {}
        for method in ("initial", *METHODS):
            p = folder / model / (method + ".json")
            original = export(model, method, cfg(model)["run"], p)
            check(
                export(model, method, cfg(model)["run"], p) == original,
                "idempotent export",
            )
            refs[model][method] = p
        r = reports[model] = replay(model)
        check(
            (r["logical"], r["physical"], r["reused"]) == (24576, 24320, 256),
            "physical counts",
        )
        for method, anchor in zip(METHODS, expected[model]):
            arm = r["arms"][method]
            check(
                [arm["actions"][k] for k in ACTIONS] + [arm["updates"]] == anchor,
                "action anchor",
            )
            check(
                arm["empty"] == ([40] if model == G and method == "grpo" else []),
                "empty step",
            )
    result = dict(
        data=data,
        training=reports,
        faults=faults(folder, refs),
        synthetic=numerical(),
        implementation=lock,
    )
    check(
        not any(
            k in sys.modules
            for k in (
                "vllm",
                "src.kbat.baseline.runtime",
                "src.kbat.baseline.worker",
                "src.kbat.baseline.judge",
                "src.kbat.baseline.native",
            )
        ),
        "unexpected import",
    )
    print(js(result))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
