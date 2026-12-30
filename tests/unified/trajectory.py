"""Read-only CPU verifier of bounded unified device runs, including each parent."""

import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from research.scientific_config import resolve
from src.kbat.common import check, digest, read, sha
from src.kbat.unified.device import Device
from src.kbat.unified.history import History
from src.kbat.unified.state import State, Journal, identity
from src.kbat.orchestration.state import checksum
from src.kbat.isdpo.inputs import slots


def inspect(root, history):
    binding = read(root / "binding.json")
    ident = binding["identity"]
    rt = ident["runtime"]
    recipe, p = resolve(ident["method"], suite=rt["suite"], platform=rt["platform"])
    check(
        ident == identity(ident["run_id"], p, ident["source"], rt)
        and ident["backend_identity"] == "unified_cuda/1"
        and history.identity == binding["history"],
        "identity or frozen history",
    )
    isd = recipe.zero == "SDPO"
    d = Device(SimpleNamespace(store=root, archive=history), [], isd, rt)
    d.inputs(p, recipe)
    journal = Journal(root, ident)
    journal.load(True, d.verify_evidence)
    evidence = []
    previous = []
    for n in range(1, journal.n + 1):
        folder = root / f"step-{n:03}"
        rec = read(folder / "commit.json")
        pkt = torch.load(
            folder / "state.pt", weights_only=True, mmap=True, map_location="cpu"
        )
        State.validate(pkt, p["recipe"], isd)
        tx = rec["evidence"]
        check(
            pkt["identity"] == ident
            and checksum(pkt) == rec["state"]
            and pkt["transaction"] == tx
            and pkt["history"][:-1] == previous
            and pkt["version"] == rec["version"] == tx["after"],
            "chain state",
        )
        previous = pkt["history"]
        report = previous[-1]
        # State.capture roundtrips history through JSON. Restore integer slot keys before hashing.
        gate = report.copy()
        if not isd:
            gate.pop("N")
        if "denominators" in gate:
            gate["denominators"] = {int(k): v for k, v in gate["denominators"].items()}
        check(digest(gate) == tx["gate"], "gradient report")
        adapter = root / f"online/step-{n+1:03}/adapter_model.safetensors"
        saved = load_file(str(adapter), device="cpu")
        named = {k.replace(".default.", "."): v for k, v in pkt["student"].items()}
        check(
            saved.keys() == named.keys()
            and all(
                x.dtype == saved[k].dtype and torch.equal(x, saved[k])
                for k, x in named.items()
            ),
            "Student export",
        )
        bound = read(root / f"bound-{n:03}.json")
        samples = [
            read(root / f"online/step-{n:03}/{key}.json")["record"]
            for key in bound["keys"]
        ]
        graded = read(root / f"graded-{n:03}.json")
        scored = {
            k: graded[k]
            for k in (
                "actions",
                "labels",
                "masks",
                "rewards",
                "selected",
                "advantage",
                "strict",
                "rule",
            )
        }
        loss = {
            k: report.get(k)
            for k in (
                "D_loss",
                "R_loss",
                "R_norm",
                "D_norm",
                "joint",
                "clip_norm_return",
                "lr",
                "N",
                "R",
                "D",
                "grad_sha",
                "D_tokens",
                "R_tokens",
                "denominators",
            )
        }
        nxt = None
        if n < 64:
            batch, pairs, roster = d.prepare_batch(n + 1)
            os.environ["KBAT_1024_MODEL"] = p["model"]
            from src.kbat.baseline.runtime import fingerprint

            version = fingerprint(saved)
            items = slots(d.cfg, pairs, n + 1, version)
            nxt = digest(
                [batch["ids"], [s.seed for s in items], [s.key for s in items]]
            )
            if n < journal.n:
                after = read(root / f"bound-{n+1:03}.json")
                check(
                    after["version"] == version
                    and after["keys"] == [s.key for s in items]
                    and after["adapter"] == tx["adapter"],
                    "next input",
                )
        rng = pkt["rng"]
        row = dict(
            batch=n,
            head=digest(rec),
            updates=pkt["optimizer_updates"],
            cursor=pkt["cursor"],
            state=rec["state"],
            adapter=tx["adapter"],
            student=checksum(pkt["student"]),
            optimizer=checksum(pkt["optimizer"]),
            ema=checksum(pkt["ema"]),
            scheduler=pkt["scheduler"],
            rng={k: checksum(v) for k, v in rng.items()},
            logical=[checksum(x) for x in rng["logical"]],
            questions=digest(read(root / f"score-{n:03}.json")["batch"]["ids"]),
            initial_behavior=bound["version"],
            initial_adapter=bound["adapter"],
            prompts=digest([s["prompt_sha"] for s in samples]),
            seeds=digest([s["seed"] for s in samples]),
            slots=digest(bound["keys"]),
            tokens=[digest(s["token_ids"]) for s in samples],
            lengths=[len(s["token_ids"]) for s in samples],
            answers=tx["answers"],
            reused=len(tx["reused"]),
            lp=digest(tx["lp_files"]),
            scoring=digest(scored),
            routes=dict(Counter(graded["actions"])),
            mask=digest(scored["masks"]),
            rewards=digest(scored["rewards"]),
            loss=loss,
            report=digest(report),
            next_input=nxt,
        )
        evidence.append(row)
        del pkt, named, saved
    return dict(identity=ident, head=journal.parent, steps=evidence)


def distance(a, b):
    if torch.is_tensor(a):
        check(a.dtype == b.dtype and a.shape == b.shape, "incompatible tensors")
        if torch.equal(a, b):
            return (True, 0.0)
        return (torch.allclose(a, b, atol=1e-8, rtol=1e-5), float((a - b).abs().max()))
    if isinstance(a, dict):
        check(a.keys() == b.keys(), "state keys")
        parts = [distance(a[k], b[k]) for k in a]
    elif isinstance(a, (tuple, list)):
        parts = [distance(x, y) for x, y in zip(a, b, strict=True)]
    else:
        return (a == b, 0.0)
    return all(t for t, v in parts), max((v for t, v in parts), default=0.0)


def compare(roots, docs):
    a, b = docs

    def scientific(x):
        fields = x["identity"].copy()
        fields.pop("run_id")
        rt = fields["runtime"].copy()
        check(fields.pop("runtime_identity") == digest(rt), "runtime fingerprint")
        # Observers only. Keep all scheduling, RNG and scientific options.
        check(type(rt.pop("telemetry")) is bool, "telemetry flag")
        fields["runtime"] = rt
        return fields

    check(scientific(a) == scientific(b), "unpaired identities")
    out = []
    for x, y in zip(a["steps"], b["steps"], strict=True):
        n = x["batch"]
        changed = [k for k in x if k not in ("head", "state") and x[k] != y[k]]
        different = [
            i
            for i, (u, v) in enumerate(zip(x["tokens"], y["tokens"], strict=True))
            if u != v
        ]
        errors = {}
        if set(changed) & {"student", "optimizer", "ema"}:
            left, right = [
                torch.load(
                    r / f"step-{n:03}/state.pt",
                    map_location="cpu",
                    mmap=True,
                    weights_only=True,
                )
                for r in roots
            ]
            for k in ("student", "optimizer", "ema"):
                errors[k] = distance(left[k], right[k])
        out.append(dict(batch=n, different=changed, answers=different, errors=errors))
    return out


if __name__ == "__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", required=True, type=Path)
    parser.add_argument("stores", type=Path, nargs="+")
    a = parser.parse_args()
    torch.set_num_threads(1)
    hist = History(a.history)
    docs = [inspect(root, hist) for root in a.stores]
    delta = compare(a.stores, docs) if len(docs) == 2 else None
    check(not torch.cuda.is_initialized(), "unexpected CUDA context")
    print(json.dumps(dict(runs=docs, comparison=delta), allow_nan=False))
