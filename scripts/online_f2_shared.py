"""Read-only RQ3 Zero v2 F2 provider plus one sealed, content-addressed selection overlay."""

import argparse
import csv
import importlib
import importlib.metadata as metadata
import json
import os
import platform
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.kbat.baseline import core
from src.kbat.common import digest, read, sha, write

PIN = "c243e1ce19d02b0b349d98a809baf1b5fb1162dde4ed4a432db59161392cbee9"


def prepare(a):
    # Independently derive PI and optimize the four rational deviations from the original labels.
    bank = read(a.prior / "bank.json")["graphs"]
    plan = read(a.data / "plan.json")
    tok = core.tokenizer(core.Q)
    with (a.prior / "disclosures.csv").open() as f:
        expected = {r["key"]: r for r in csv.DictReader(f)}
    assert (
        sha(a.prior / "disclosures.csv")
        == read(a.prior / "VALIDATION.json")["files"]["disclosures.csv"]
    )
    picks = {}
    audit = []
    for q, row in bank.items():
        path = a.graphs / row["file"]
        assert sha(path) == row["sha"]
        nodes = read(path)["dag"]["nodes"]
        raw = read(a.data / "inputs" / q)
        assert sha(a.data / "inputs" / q) == plan["files"][q]
        parents = {x["id"]: set(x["parents"]) for x in nodes}
        claim = {x["id"]: x["claim"].strip() for x in nodes}

        def depth(k):
            return 1 + max((depth(v) for v in parents[k]), default=0)

        order = sorted(parents, key=depth)

        def text(ids):
            selected = [k for k in order if k in ids]
            parts = []
            for i, k in enumerate(selected, 1):
                assert parents[k] <= ids
                refs = [f"[{j}]" for j, v in enumerate(selected, 1) if v in parents[k]]
                parts.append(
                    f"[{i}] "
                    + claim[k]
                    + (" (requires " + ", ".join(refs) + ")" if refs else "")
                )
            return "\n".join(parts)

        def cost(ids):
            return (len(ids), len(tok.encode(text(ids), add_special_tokens=False).ids))

        sets = []
        lengths = []
        hashes = {}
        for r in raw["rows"]:
            ref = expected[r["key"]]
            pi = frozenset(json.loads(ref["p"]))
            assert (
                int(ref["N"]) == r["N"] == len(r["y"])
                and r["mask"] == [1] * r["N"]
                and digest(r["y"]) == r["tokens_sha"]
            )
            assert digest(raw["pi"][r["pi"]]) == r["pi"]
            assert ref["qid"] == q and cost(pi) == (
                len(pi),
                int(ref["adaptive_f2_knowledge"]),
            )
            sets.append(pi)
            lengths.append(r["N"])
            hashes[pi] = r["pi"]
        size = cost(set(order))
        dims = list(map(cost, sets))

        def scores(s):
            val = cost(s)
            return tuple(
                Fraction(
                    sum(w * (val[j] - d[j]) for w, d in zip(ws, dims)),
                    sum(ws) * size[j],
                )
                for ws in ([1] * 8, lengths)
                for j in (0, 1)
            )

        def key(s):
            return sum(map(abs, scores(s))), [order.index(x) for x in order if x in s]

        best = min(set(sets), key=key)
        assert all(
            set(json.loads(expected[r["key"]]["shared_matched"])) == best
            for r in raw["rows"]
        )
        picks[q] = hashes[best]
        byslot = [int(r["pi"] != picks[q]) for r in raw["rows"]]
        e = scores(best)
        audit.append(
            dict(
                qid=q,
                variants=len(set(sets)),
                changed=sum(byslot),
                affected=sum(i * j for i, j in zip(byslot, lengths)),
                N=sum(lengths),
                nodes=len(best),
                teacher=len(raw["pi"][picks[q]]),
                node_error=float(e[0] * size[0]),
                knowledge_error=float(e[1] * size[1]),
                weighted_nodes=float(e[2] * size[0]),
                weighted_knowledge=float(e[3] * size[1]),
            )
        )
    assert (
        len(picks) == 184
        and sum(r["changed"] for r in audit) == 179
        and sum(r["affected"] for r in audit) == 995510
    )
    assert sum(r["variants"] == 1 and r["changed"] == 0 for r in audit) == 119
    obj = dict(
        name="Shared-Matched",
        version=1,
        internal_arm="F2",
        protocol=PIN,
        base_plan=sha(a.data / "plan.json"),
        graphs=sha(a.prior / "bank.json"),
        selection="four-normalized-l1-v1",
        order=digest(plan["batches"]),
        config=plan["config"],
        adapter_sha=sha(Path(__file__)),
        picks=picks,
    )
    if a.overlay.exists():
        assert read(a.overlay) == obj
    else:
        write(a.overlay, obj, exclusive=True)
    with a.overlay.with_suffix(".csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=audit[0])
        w.writeheader()
        w.writerows(audit)
    print("overlay", sha(a.overlay), flush=True)


def open_data(a):
    code = a.code.resolve()
    data = a.data.resolve()
    assert sha(code / "protocol.json") == PIN
    protocol = read(code / "protocol.json")
    for f, h in protocol["source"].items():
        assert sha(code / f) == h
    for k, v in read(code / "dependencies.json").items():
        assert (
            platform.python_version() if k == "python" else metadata.version(k)
        ) == v
    assert (
        sha(data / "plan.json") == protocol["data"]
        and sha(data / "consumption.json") == read(data / "plan.json")["reference"]
    )
    sys.path.insert(0, str(code))
    zero = importlib.import_module("zero")
    assert Path(zero.__file__).resolve() == code / "zero.py"
    lock = read(a.overlay)
    h = sha(a.overlay)
    assert (
        lock["protocol"] == PIN
        and lock["base_plan"] == protocol["data"]
        and lock["adapter_sha"] == sha(Path(__file__))
    )
    if a.overlay_pin:
        assert a.overlay_pin == h

    class Matched(zero.Plan):
        def rows(self, step):
            rows = super().rows(step)
            for q in {r["qid"] for r in rows}:
                group = [r for r in rows if r["qid"] == q]
                assert len(group) == 8
                available = {
                    digest(r["options"]["frontier"]): r["options"]["frontier"]
                    for r in group
                }
                selected = available[lock["picks"][q]]
                for r in group:
                    r["options"]["frontier"] = selected
            return rows

    plan = Matched(data)
    plan.id = digest([plan.id, h])
    assert (
        set(lock["picks"]) == set(plan.lock["files"])
        and lock["order"] == digest(plan.lock["batches"])
        and lock["config"] == plan.lock["config"]
    )
    return zero, zero.Data(plan, "F2")


def preflight(a):
    zero, data = open_data(a)
    original = zero.Data(zero.Plan(a.data), "F2")
    assert data.cfg == original.cfg and data.pin != original.pin
    seen = set()
    counts = [0] * 5
    changed = set()
    for i in range(1, 93):
        out = data.batch(i)
        base = original.batch(i)
        assert len(out) == len(base) == 16
        for r, s in zip(out, base, strict=True):
            assert r["key"] not in seen
            seen.add(r["key"])
            u = r.pop("u")
            v = s.pop("u")
            assert r == s and r["mask"] == [1] * r["N"] and r["N"] == len(r["y"])
            if u != v:
                changed.add(r["qid"])
            counts[0] += r["N"]
            counts[1] += int(u != v)
            counts[2] += r["N"] * (u != v)
            counts[3] += len(u)
    assert (
        len(seen) == 1472
        and counts[:3] == [7171001, 179, 995510]
        and len(changed) == 65
    )
    print("PASS", len(seen), counts[:3], counts[3] / 1472, "identity", data.pin)


def training(a):
    assert (
        a.authorize == "SHARED_MATCHED_92"
        and a.overlay_pin
        and a.job_root
        and a.model
        and a.checkout
    )
    assert (
        a.code.parent == a.data.parent and "shared-matched" in a.job_root.name.lower()
    )
    zero, data = open_data(a)
    entry = importlib.import_module("entry")
    entry.offline()
    job = importlib.import_module("train_zero")
    assert entry.inspect_package(a.code.parent, PIN) == PIN
    model = job.safe(a.model)
    dest = job.safe(a.job_root)
    checkout = job.safe(a.checkout)
    assert not dest.is_relative_to(a.code.parent) and not dest.is_relative_to(checkout)
    cfg = read(a.code / "model.json")
    assert model.name == cfg["revision"]
    for k, h in cfg["files"].items():
        job.checked(model / k, h)
    assert {
        p.name for p in model.iterdir() if p.suffix in (".bin", ".py", ".safetensors")
    } == {k for k in cfg["files"] if k.endswith(".safetensors")}
    assert os.environ.get("KBAT_DEVICE_LOCKS") and not job.torch.cuda.is_initialized()
    from src.kbat.devices import reserve

    job.torch.set_num_threads(1)
    with reserve(a.num_gpus) as devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
        net = job.runtime.setup(model)[0]
        with job.Team(net, devices, model) as team:
            trainer = job.Job(data, team, dest)
            trainer.ident.update(disclosure="Shared-Matched", overlay=a.overlay_pin)
            assert trainer.ident["protocol"] == PIN
            result = trainer.execute(a.resume)
            assert trainer.state.updates == 92
            job.tools.publish(
                trainer.root / "done-92.json",
                dict(
                    job=dest.name,
                    identity=trainer.ident,
                    head=result["head"],
                    arm="F2",
                    step=92,
                    version=trainer.state.version,
                    result=result,
                ),
            )


if __name__ == "__main__":
    os.umask(0o077)
    assert __debug__
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("prepare", "preflight", "train"))
    for k in [
        "code",
        "data",
        "overlay",
        "graphs",
        "prior",
        "model",
        "job-root",
        "checkout",
    ]:
        p.add_argument("--" + k, type=Path, required=k in ["code", "data", "overlay"])
    p.add_argument("--num-gpus", type=int, choices=range(1, 5), default=1)
    p.add_argument("--overlay-pin")
    p.add_argument("--authorize")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.action == "train":
        training(a)
    else:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        if a.action == "prepare":
            prepare(a)
        preflight(a)
