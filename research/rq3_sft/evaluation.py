"""CPU-only bridge to the existing bare and Level 1 lane/worker interface."""

import argparse
import json
import os
import sys
import shutil
import hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expert
from tools import check, read, sha, dig, js
from src.kbat import handoff
from portable import dump

FILES = {
    "input/protocol.json": "9f9e959fa924a907656587fc20450520180eef1d72b70b6083e1aa4782d3f68e",
    "input/prompts.json": "7b1f75cacf568ccd95f712f8c7e9f1a0899273a3d22c19e1806265049545a1a0",
    "input/slots.json": "51fe036dabc614ceeb0cbcff3b57f93c9d4816935d4aa6586c3660633a9d33db",
    "input/L1-slots.json": "77d20aadc1d7a76364dee68bbdeaef03533eb30e5b84a5e36c268f7f4c06b591",
    "input/L1-prompts.json": "3b745f3c47a0d248a21fe6070185b27f4ae144bbdf68e697733ea876038a203d",
    "code/worker.py": "e63f7f6c359433ad29900f6db36f9ab091b43053158d13c1965b11c908ed8e7c",
    "code/common_eval.py": "f42dd3d96144dc84c459a9132f48407c58f9af6ae8628e11c8655e5ec170fe52",
    "code/lane.py": "ee9aa1730eb8090c334c69bc490d443adcd66dabc19002337e3af1e92d98f231",
}


def bundle(root):
    for name, h in FILES.items():
        check(sha(root / name) == h, name)
    return read(root / "input/protocol.json")


def bare(root):
    # Continue the existing identity-bound seed rule with new, disjoint arm names.
    original = read(root / "input/slots.json")
    questions = {r["qid"]: r["input"] for r in original}
    known = {r["seed"] for r in original}
    scope = "KBAT-RQ3-Zero-v2-six-arm-bare-184x8"
    out = []
    for q, x in sorted(questions.items()):
        for a in expert.ARMS:
            for j in range(8):
                counter = 0
                while True:
                    b = json.dumps(
                        [scope, 460802, a, q, j, counter], separators=(",", ":")
                    ).encode()
                    seed = (
                        1
                        + int.from_bytes(hashlib.sha256(b).digest(), "big") % 2147483646
                    )
                    if seed not in known:
                        break
                    counter += 1
                known.add(seed)
                out.append(
                    dict(qid=q, input=x, draw=j, arm=a, counter=counter, seed=seed)
                )
    return out


def requests(root, pro, arm, model, weight, suite):
    level = suite == "level1"
    prompts = read(root / ("input/L1-prompts.json" if level else "input/prompts.json"))
    slots = (
        read(root / "input/L1-slots.json")
        if level
        else [r for r in bare(root) if r["arm"] == arm]
    )
    jobs = {}
    for s in slots:
        if level:
            req = dict(
                prompt_token_ids=prompts[s["input"]],
                seed=s["seed"],
                cap=8192,
                slot=s["slot"],
                protocol=s["protocol"],
            )
            check(dig(req) == s["request_sha"], "level1 request")
            k = dig([weight, req])
        else:
            k = dig(dict(s, model=model, protocol=dig(pro)))
        jobs[k] = dict(key=k, input=s["input"], seed=s["seed"], model=model)
    check(
        len(jobs)
        == len(slots)
        == len({(r["qid"], r["draw"]) for r in slots})
        == (1480 if level else 1472)
        and {r["input"] for r in slots} == set(prompts)
        and all(dig(v) == k for k, v in prompts.items()),
        "coverage",
    )
    return prompts, jobs, [dict(r, key=k) for k, r in zip(jobs, slots, strict=True)]


def prepare(root, store, out, suite):
    pro = bundle(root)
    rec = read(store / "verified.json")
    m = rec["model"]
    a = rec["arm"]
    t = rec["terminal"]
    i = t["identity"]
    handoff.check_adapter(store / "final", fixed=True)
    check(pro["base_descriptor"] == handoff.BASE, "B0")
    weight = dig(
        dict(
            base=handoff.BASE,
            adapter={k: t["files"][k] for k in [handoff.CONFIG, handoff.WEIGHT]},
        )
    )
    check(
        a in expert.ARMS
        and t == read(store / "terminal.json")
        and t["step"] == 92
        and i["arm"] == a
        and i["protocol"] == expert.pin()
        and i["method"] == expert.SPEC["method"]
        and i["backend_identity"] == "zero_offline_v2/real"
        and i["stage"] == "TRAIN"
        and i["rq3_job"] == store.parents[3].name
        and i["source_commit"] == os.environ["KBAT_SFT_COMMIT"]
        and t["head"] == dig(rec["commit"]) == rec["head"]
        and rec["commit"] == read(store / "step-092/commit.json")
        and rec["commit"]["identity"] == i
        and rec["commit"]["version"] == m["version"] == t["version"]
        and Path(m["path"]) == store / "final",
        "terminal handoff",
    )
    for k, field in [
        ("adapter_model.safetensors", "sha"),
        ("adapter_config.json", "config"),
    ]:
        check(t["files"][k] == m[field] == sha(store / "final" / k), "adapter")
    prompts, jobs, slots = requests(root, pro, a, m["sha"], weight, suite)
    for name in ("verified.json", "terminal.json", "step-092/commit.json"):
        check((store / name).is_file() and not (store / name).is_symlink(), "receipt")
    check(
        not any(out.is_relative_to(f) for f in [expert.REPO, root, store]),
        "separate eval output",
    )
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for folder in ["tmp", ".cache", "claims", "gpu", "logs", "loads", "raw", "inputs"]:
        (out / folder).mkdir()
    for name in ["worker.py", "common_eval.py", "lane.py"]:
        shutil.copyfile(root / "code" / name, out / name)
        check(sha(out / name) == FILES["code/" + name], "worker copy")
    for name, value in [
        ("verified", rec),
        ("inputs/models", {a: m}),
        ("inputs/protocol", pro),
        ("inputs/prompts", prompts),
        ("inputs/jobs", jobs),
        ("inputs/slots", slots),
    ]:
        dump(out / (name + ".json"), value)
    paths = [p for p in out.rglob("*") if p.is_file()]
    lock = dict(
        freeze=dig([FILES, suite, expert.pin(), a]),
        bindings={str(p.relative_to(out)): sha(p) for p in paths},
    )
    dump(out / "lock.json", lock)
    print(js(dict(arm=a, suite=suite, count=len(jobs), TC_EVAL_LOCK=dig(lock))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["source", "store", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--suite", choices=["bare", "level1"], required=True)
    args = p.parse_args()
    prepare(args.source.resolve(), args.store.resolve(), args.out.resolve(), args.suite)
