"""CPU evidence replay, blind Judge pilot exchange and opt-in zero-update smoke."""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.kbat.baseline import core  # noqa: E402
from src.kbat.common import check, digest, read, sha, write  # noqa: E402


def pilot(args):
    """Offline by default. Only a separately approved single slot can leave the host."""
    from research.scientific_config import resolve
    from src.kbat.baseline.loader import dataset
    from src.kbat.online_f2.judge import INSTRUCTIONS, Inbox, Judge, Pending, Store
    from src.kbat.online_f2.knowledge import load_bank

    _, p = resolve("m1-f")
    bank = load_bank(
        dataset(p["recipe"])[0],
        args.out / "bank.json",
        graph_root=args.rq2 / "graphs",
        complete=False,
    )
    data = args.zero / "inputs/data"
    plan = read(data / "plan.json")
    chosen = sorted(bank, key=lambda q: digest(["judge-pilot-v1", q]))[:16]
    root = args.out / "pilot"
    tok = core.tokenizer(core.Q)
    store = Store(
        root / "cache",
        Judge(
            args.version,
            "rq2-establishment-pilot-v1",
            digest(INSTRUCTIONS.encode()),
            Inbox(root, tok),
        ),
    )
    counts = dict(
        questions=len(chosen), requests=0, nodes=0, tokens=0, valid=0, pending=0
    )
    index = []
    for q in chosen:
        src = data / "inputs" / q
        check(sha(src) == plan["files"][q], "pilot input")
        g = bank[q]
        for r in read(src)["rows"]:
            check(digest(r["y"]) == r["tokens_sha"], "answer")
            counts["requests"] += 1
            counts["nodes"] += len(g.order)
            counts["tokens"] += len(r["y"])
            try:
                labels, uid = store.ask(
                    g, r["y"], step=1, epoch=1, slot=r["slot"], key="pilot-" + r["key"]
                )
            except Pending as exc:
                counts["pending"] += 1
                uid = str(exc).split()[-1]
            else:
                counts["valid"] += 1
            f = root / "requests" / (uid + ".json")
            index.append(
                dict(request=uid, input=digest(read(f)), qid=q, slot=r["slot"])
            )
    check(len(set(a["request"] for a in index)) == 128, "pilot coverage")
    write(root / "private-index.json", index)
    write(root / "status.json", counts)
    print(counts)
    if args.approved_one is not None:
        check(
            args.client_root
            and 0 <= args.approved_one < len(index)
            and args.version == "luna-proposed-v1",
            "single pilot scope",
        )
        entry = index[args.approved_one]
        return one_request(root, entry, args.client_root)


def one_request(root, entry, export):
    """No queue. An ambiguous send is never automatically replayed."""
    import json
    import runpy

    from src.kbat.common import js

    for name, pin in {
        "luna_first.py": "841254c4bc5e844d3ff61c6a1aa52eed06deaee23a93c7f8166b642aac03e17f",
        "luna.py": "30dc957786239879c3ba65dcfd2cd037b38457d816b0d163a2be22346571f670",
        "scripts/check_returns.py": "fd4b21c983ea8d3a0d629491d4cea8c1fb00510e99b19faa4f02de2075321042",
    }.items():
        check(sha(export / name) == pin, "client fingerprint")
    api = runpy.run_path(str(export / "luna_first.py"))
    uid = entry["request"]
    dest = root / "responses" / (uid + ".json")
    if dest.exists():
        return
    packet = read(root / "requests" / dest.name)
    check(
        digest(packet) == entry["input"]
        and set(packet) == {"targets", "student", "question", "instructions"},
        "pilot binding",
    )
    host, model, key = api["settings"]()
    check(
        host == ("api.openai.com", 443, "/v1/chat/completions", "chat")
        and model == "gpt-6-luna",
        "client identity",
    )
    req = json.loads(api["payload"]("chat", model, js(packet)))
    req.update(max_completion_tokens=2048, store=False, service_tier="default")
    req["messages"].insert(
        0, dict(role="developer", content=packet["instructions"] + " Only output JSON.")
    )
    body = js(req).encode()
    raw = root / "receipts" / dest.name
    if not raw.exists():
        check(key and len(body) < 260000, "credential or input")
        write(
            root / "attempts" / dest.name,
            dict(body=digest(body), cap=2048),
            exclusive=True,
        )
        reply = api["post"](host, os.environ[key], body)
        write(raw, dict(body=digest(body), reply=reply), exclusive=True)
    receipt = read(raw)
    check(receipt["body"] == digest(body), "request drift")
    result = receipt["reply"]
    check(
        result["model"] == model and len(result["choices"]) == 1,
        "actual model or count",
    )
    choice = result["choices"][0]
    check(
        choice["finish_reason"] == "stop" and not choice["message"].get("refusal"),
        "incomplete",
    )

    def unique(items):
        check(len(items) == len(dict(items)), "duplicate field")
        return dict(items)

    labels = json.loads(choice["message"]["content"], object_pairs_hook=unique)[
        "labels"
    ]
    check(
        labels.keys() == {n["id"] for n in packet["targets"]}
        and set(labels.values()) <= {"YES", "NO", "PARTIAL", "UNKNOWN"},
        "response coverage",
    )
    write(
        dest,
        dict(request=uid, input=entry["input"], labels=labels, usage=result["usage"]),
        exclusive=True,
    )
    print("receipt saved", result["usage"]["total_tokens"], "tokens")


def smoke(args):
    """Only after explicit GPU approval. No optimizer and no rollout."""
    check(
        args.approved and os.environ.get("CUDA_VISIBLE_DEVICES", "").isdigit(),
        "one assigned GPU and explicit approval required",
    )
    import torch

    from src.kbat.baseline.loss import frozen_teacher
    from src.kbat.online_f2.diagnostic_device import diagnostic_device
    from src.kbat.objectives import hidden
    from src.kbat.online_f2.loss import forward_slot

    data = args.zero / "inputs/data"
    plan = read(data / "plan.json")
    q = plan["batches"][0][0]
    f = data / "inputs" / q
    check(sha(f) == plan["files"][q], "fixture file")
    item = read(f)
    r = item["rows"][0]
    x, h, y = item["x"], item["pi"][r["pi"]], r["y"][:64]
    check(
        digest(h) == r["pi"]
        and digest(r["y"]) == r["tokens_sha"]
        and all(r["mask"][: len(y)]),
        "fixture identity",
    )
    os.environ["KBAT_1024_MODEL"] = core.Q
    with diagnostic_device(args.shared_lease):
        from src.kbat.baseline import runtime

        start = time.monotonic()
        net, ps, _, _ = runtime.setup()
        from research.scientific_config import resolve

        check(
            runtime.fingerprint(runtime.adapter(net))
            == resolve("m1-f")[1]["recipe"]["initial"],
            "B0 identity",
        )
        rng = torch.cuda.get_rng_state()

        def grad():
            check(all(p.grad is not None for p in ps), "gradient coverage")
            return torch.cat([p.grad.detach().flatten().cpu() for p in ps])

        value = forward_slot(
            net, x, h, y, 16, {"online_forward": 1.0}, {}, runtime.STOPS
        )
        got = grad()
        net.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        head = net.get_output_embeddings()
        with torch.no_grad():
            t, ii = head(frozen_teacher(net, h, y)).float().topk(128)
        net.train()
        s = head(hidden(net, x, y)).gather(1, ii).float()
        ref = (t.softmax(-1) * (t.log_softmax(-1) - s.log_softmax(-1))).sum(-1).mean()
        (ref / 16).backward()
        expected = grad()
        check(
            torch.isfinite(got).all()
            and torch.isfinite(expected).all()
            and expected.norm() > 0,
            "nonfinite/empty gradients",
        )

        # Long FP32 vector norm reductions lose precision on the CPU. Preserve the
        # softmax reference, then isolate its rounding from the native exp(log_p).
        def compare(a, b):
            a, b = a.double(), b.double()
            return (
                float(torch.dot(a, b) / (a.norm() * b.norm())),
                float((a - b).norm() / b.norm()),
            )

        cos, relative = compare(got, expected)
        net.zero_grad(set_to_none=True)
        torch.cuda.set_rng_state(rng)
        net.train()
        same = head(hidden(net, x, y)).gather(1, ii).float()
        logt = t.log_softmax(-1)
        paired = (logt.exp() * (logt - same.log_softmax(-1))).sum(-1).mean()
        (paired / 16).backward()
        paired_cos, paired_l2 = compare(got, grad())
        check(abs(cos) <= 1 + 1e-12 and abs(paired_cos) <= 1 + 1e-12, "invalid cosine")
        report = dict(
            positions=len(y),
            input_sha=sha(f),
            updates=0,
            loss=value,
            reference=ref.item(),
            cosine=cos,
            relative_l2=relative,
            matched_cos=paired_cos,
            matched_l2=paired_l2,
            matched_loss=float(paired.detach()),
            device=torch.cuda.get_device_name(),
            peak_bytes=torch.cuda.max_memory_allocated(),
            seconds=time.monotonic() - start,
        )
        write(args.out / "smoke.json", report, exclusive=True)
        print(report)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("replay", "judge-pilot", "gpu-smoke"):
        p = sub.add_parser(action)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--zero", type=Path, required=True)
        if action != "gpu-smoke":
            p.add_argument("--rq2", type=Path, required=True)
        if action == "judge-pilot":
            p.add_argument("--version", required=True)
            p.add_argument(
                "--approved-one",
                type=int,
                help="after separate paid authorization only, zero-based pilot index",
            )
            p.add_argument("--client-root", type=Path)
        if action == "gpu-smoke":
            p.add_argument("--shared-lease", type=Path)
            p.add_argument("--approved", action="store_true", required=True)
        if action == "replay":
            for name in ("judge", "legacy", "grpo", "luna"):
                p.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    check(
        __debug__
        and args.out.is_absolute()
        and args.out.resolve() == args.out
        and not args.out.is_relative_to(ROOT),
        "private output required",
    )
    if args.action == "gpu-smoke":
        return smoke(args)
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    if args.action == "judge-pilot":
        return pilot(args)
    from src.kbat.online_f2.replay import replay
    from src.kbat.online_f2.study import analyze, costs

    replay(args.rq2, args.zero, args.judge, args.legacy, args.grpo, args.out)
    analyze(args.out, args.rq2)
    costs(args.out, args.judge, args.grpo, args.luna)


if __name__ == "__main__":
    main()
