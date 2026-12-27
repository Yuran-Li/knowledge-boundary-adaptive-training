"""Frozen recipes. Paths and job names never enter the scientific fingerprint."""

import os, subprocess, re, csv
from pathlib import Path
from functools import lru_cache
from ..common import ROOT, check, digest, read, commit, local, lines
from ..handoff import actual
from ..prompts import SYSTEM

Q, G = MODELS = ("qwen3-4b", "gemma3-4b-it")
METHODS = ("m1", "m1-f", "grpo")
SUITES = ("level1", "level2")
C = ROOT / "configs/kbat1024"


@lru_cache
def private():
    here = os.environ.get("KBAT_DATA_ROOT")
    return (
        Path(here).resolve()
        if here
        else Path(
            subprocess.check_output(
                [
                    "git",
                    "-C",
                    ROOT,
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-common-dir",
                ],
                text=True,
            ).strip()
        ).parent
    )


def archive():
    return local(private(), "data/kbat1024/v1")


def cfg(name):
    check(name in (*MODELS, *METHODS, *SUITES, "common", "data.lock"), "unknown recipe")
    return read(C / (name + ".json"))


def integrity():
    check(__debug__, "optimized Python is unsupported")
    lock = read(C / "locks.json")
    for path, h in lock.items():
        check(actual(local(ROOT, path)) == h, "locked source/config changed: " + path)
    return digest(lock)


@lru_cache
def inventory():
    p = local(archive(), "inventory.json")
    check(actual(p) == cfg("data.lock")["inventory"], "inventory")
    return read(p)


def asset(name):
    p = local(archive(), name)
    check(actual(p) == inventory()[name], "private release digest " + name)
    return p


def table(name):
    with asset(name).open() as f:
        return list(csv.DictReader(f))


def profile(model):
    base = cfg(model)["base"]
    files = base["files"]
    tok = files["tokenizer.json"]
    template = files["tokenizer_config.json"]
    if model == G:
        template = digest([template, files["chat_template.json"]])
    return base, tok, template


def snapshot(model, full=False):
    base = cfg(model)["base"]
    p = (
        archive() / model / "model" / base["revision"]
        if model == G
        else Path(read(private() / "models/location.json")["snapshot"])
    )
    check(p.is_absolute() and p.name == base["revision"], "base revision")
    for k, h in base["files"].items():
        if full or not k.endswith(".safetensors"):
            check(actual(p / k) == h, "base digest " + k)
    return p


def model_for(c):
    m = G if c["arm"].startswith("Gemma-") else Q
    check(c["arm"] in cfg(m)["arms"].values(), "unknown 1024 arm")
    return m


def recipe(model, method):
    info = cfg(model)
    a = info["arms"][method]
    labels = dict(arm=a, method_id=info["run"] + "/" + a)
    out = {}
    sources = {}
    for name, part in [
        ("common", cfg("common")),
        (model, info["train"]),
        (method, cfg(method)),
        ("registry", labels),
    ]:
        check(not out.keys() & part.keys(), "conflicting overrides")
        out.update(part)
        sources.update(dict.fromkeys(part, name))
    base, tok, tpl = profile(model)
    check(
        out["behavior"]
        == digest(
            [
                base,
                tok,
                tpl,
                "vllm-0.8.4",
                out["context"],
                info["eval"]["engine"]["eos"],
                out["sampling"],
                out["manifest_sha"],
                42,
                8,
                16,
                "bf16-lora64",
            ]
        ),
        "behavior fingerprint",
    )
    return out, sources


def diff(model):
    arms = {m: recipe(model, m)[0] for m in METHODS}
    return {
        k: {m: c[k] for m, c in arms.items()}
        for k in arms["m1"]
        if len({digest(c[k]) for c in arms.values()}) > 1
    }


def destination(model, method, run):
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", run) is not None, "run ID")
    return local(ROOT, f"runs/train/1024/{model}/{run}/{method}")


def plan(model, method, run=None):
    from .loader import dataset

    info = cfg(model)
    c, fields = recipe(model, method)
    rows, order, files = dataset(c)
    pf = read(asset(model + "/PREFLIGHT.json"))
    check(
        pf["status"] == "PASS"
        and (pf["initial"], pf["wave"], pf["chunk"], pf["context"])
        == (c["initial"], info["wave"], info["effective_chunk"], c["context"]),
        "historical capacity settings",
    )
    old = read(asset(f"{model}/{method}/plan.json"))
    check(
        old["config"] == c
        and old["config_sha"] == digest(c)
        and old["files"] == files
        and old["order_sha"] == digest(order)
        and old["base"] == info["base"]
        and old["code"] == cfg("data.lock")["models"][model]["code"],
        "production plan drift",
    )
    snapshot(model)
    slots = list(lines(asset(model + "/train_slots.jsonl")))
    chain = read(asset(f"{model}/{method}/chain.json"))
    check(len(chain) == 64 and len(slots) == 8192, "incomplete historical run")
    check(
        all(
            s["request"]["batch"] == b
            and s["bound"]["roster"] == digest(slots[128 * i : 128 * i + 128])
            and len(s["bound"]["keys"]) == 128
            for i, (b, s) in enumerate(zip(order, chain, strict=True))
        ),
        "roster",
    )
    directory = destination(model, method, run) if run else archive() / model / method
    hits = sum(len(r["outputs"]) for r in chain) if not run else 0
    if run and directory.exists():
        saved = read(directory / "plan.json")
        check(
            (saved["model"], saved["method"], saved["run_id"], saved["config_sha"])
            == (model, method, run, digest(c)),
            "existing run conflict",
        )
        for i in range(1, 65):
            f = directory / f"commit-{i:03}.json"
            if not f.exists():
                break
            check(
                actual(directory / f"step-{i:03}.json") == read(f)["row"], "step digest"
            )
            hits += 128
    return dict(
        model=model,
        method=method,
        baseline=f"kbat1024/v1/{model}/{method}",
        run_id=run or info["run"],
        directory=str(directory),
        config=c,
        config_sha=digest(c),
        base=info["base"],
        effective_chunk=info["effective_chunk"],
        wave=info["wave"],
        files=files,
        order_sha=digest(order),
        fields=fields,
        differences=diff(model),
        code=commit(),
        historical_commit=old["code"],
        implementation=integrity(),
        env=info["env"],
        modules=[
            "src.kbat.baseline." + k
            for k in ("runtime", "routing", "loss", "reward", "state")
        ],
        steps=len(order),
        presentations=len(rows),
        online=len(slots),
        responses_per_batch=128,
        committed_slots=hits,
        stops=info["eval"]["engine"]["eos"],
        historical_preflight=actual(asset(model + "/PREFLIGHT.json")),
        uncommitted=len(slots) - hits,
        mode="new" if run else "sealed",
        max_updates=64,
    )


def tokenizer(model):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(snapshot(model) / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    return tok


def encode(tok, model, q, external=False):
    system = (
        SYSTEM.replace("Put a single final answer", "Put the final answer")
        if external
        else SYSTEM
    )
    if model == Q:
        text = f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
    else:
        text = f"<bos><start_of_turn>user\n{system}\n\n{q.strip()}<end_of_turn>\n<start_of_turn>model\n"
    return tok.encode(text, add_special_tokens=False).ids


def prompt_pair(tok, model, c, row):
    x = encode(tok, model, row["problem"])
    h = (
        x
        if c["guidance"] == "none"
        else encode(
            tok, model, row["problem"] + c["wrapper"] + row["verified_solution"]
        )
    )
    check(
        len(x) + 8192 <= c["context"]
        and len(h) <= c["teacher_limit"]
        and len(h) + 8192 <= c["forward_capacity"],
        "length",
    )
    return x, h
