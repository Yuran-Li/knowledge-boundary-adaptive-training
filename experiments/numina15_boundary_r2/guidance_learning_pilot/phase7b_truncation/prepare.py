from shared import *
from collections import Counter
import importlib.metadata as meta
import torch
from safetensors.torch import load_file


def materialize(p, data):
    if p.exists():
        assert read(p) == data
    else:
        save(p, data)


def prepare():
    proto = read(G / "protocol.json")
    verify = read(G / "completion.json")["sha256"]
    for f in ["questions.json", "training.json"]:
        assert sha(G / f) == verify[f]
    questions = read(G / "questions.json")
    assert len(set(proto["P"])) == 402 and all(
        questions[i]["domain"] == "Zero" for i in proto["P"]
    )
    tok = tokenizer()
    gen = read(MODEL / "generation_config.json")
    assert set(gen["eos_token_id"]) == EOS and tok.eos_token_id in EOS
    assert not set(gen) - set(
        "bos_token_id do_sample eos_token_id pad_token_id temperature top_k top_p transformers_version".split()
    )
    assert tok.chat_template
    for cfg in [proto["config"], read(C / "config.yaml"), dict(gen, cap=4096)]:
        assert [cfg[k] for k in ("temperature", "top_p", "top_k", "cap")] == list(
            SAMPLE.values()
        )
    cache = read(C.parent / "phase5a_kbat/cache/encoded.json")
    prompts = {}
    endings = {}
    by_arm = {}
    provenance = {}
    smoke = {}
    tasks = {}
    raw = {}
    stats = {}
    for a, root in ARMS.items():
        d = adapter(a)
        ck = d.parent / "round2.pt"
        model = d / "adapter_model.safetensors"
        state = torch.load(ck, mmap=True, map_location="cpu", weights_only=False)[
            "adapter"
        ]
        weights = load_file(model)
        assert state.keys() == weights.keys() and all(
            state[k].dtype == v.dtype and torch.equal(state[k], v)
            for k, v in weights.items()
        )
        provenance[a] = dict(
            checkpoint=sha(ck),
            adapter=sha(model),
            config=sha(d / "adapter_config.json"),
        )
        if a == "G2":
            assert all(
                provenance[a][k] == read(G / "training.json")[k]
                for k in ("checkpoint", "adapter")
            )
        print(a, provenance[a])
        by_arm[a] = {}
        endings[a] = Counter()
        tasks[a] = []
        stats[a] = Counter()
        for dom, n in DOMAINS.items():
            folder = root / "evaluation" / a / dom
            seeds = proto["eval_seeds"][dom]
            seen = set()
            assert len(seeds) == (8 if dom in ("Zero", "Omni") else 4)
            paths = [folder / f"{i:04}.jsonl" for i in range(0, n, 16)]
            assert sorted(folder.glob("*.jsonl")) == paths
            for path in paths:
                grades = path.with_suffix(".grades")
                raw[str(path.relative_to(root))] = [sha(path), sha(grades)]
                for r, g in zip(rows(path), rows(grades), strict=True):
                    q = r["id"]
                    j = r["sample_index"]
                    key = (q, j)
                    ids = r["token_ids"]
                    p = r["prompt"]
                    assert (
                        key == (g["id"], g["sample_index"])
                        and key not in by_arm[a]
                        and 0 <= j < len(seeds)
                    )
                    assert (a, dom, seeds[j]) == (
                        r["checkpoint"],
                        r["domain"],
                        r["seed"],
                    )
                    ref = questions[q]
                    s = ref["arms"][a][j]
                    assert (ref["domain"], ref["region"]) == (dom, r["region"])
                    assert (
                        s["score"],
                        s["grade"],
                        s["parseable"],
                        s["tokens"],
                        s["truncated"],
                    ) == (
                        g["reward"],
                        g["grade"],
                        g["parseable"],
                        len(ids),
                        r["finish_reason"] == "length",
                    )
                    assert len(ids) == r["output_tokens"]
                    check_end(ids, r["finish_reason"])
                    if q not in prompts:
                        x = tok.encode(p)
                        assert (
                            x == tok.encode(p, add_special_tokens=False)
                            and tok.decode(x) == p
                        )
                        assert p.endswith("<|im_start|>assistant\n")
                        if dom != "Omni":
                            assert x == cache[q][0]
                        prompts[q] = (p, x)
                    old, x = prompts[q]
                    assert old == p
                    assert len(x) + 4096 <= (8192 if dom == "Omni" else 5120)
                    seen.add(q)
                    by_arm[a][key] = s["truncated"] and ids[-1] not in EOS
                    endings[a][
                        "eos_at_cap"
                        if s["truncated"] and ids[-1] in EOS
                        else r["finish_reason"]
                    ] += 1
                    if g["reward"] is None:
                        assert dom == "Omni" and g["grade"] == "ungradable_reference"
                    if by_arm[a][key]:
                        decoded = decode(tok, ids)
                        if decoded != r["text"]:
                            assert (
                                decoded.endswith("\ufffd")
                                and decoded.startswith(r["text"])
                                and any(
                                    decode(tok, ids[:-j]) == r["text"]
                                    for j in range(1, 5)
                                )
                            ), (repr(decoded[-60:]), repr(r["text"][-60:]))
                            stats[a]["byte_tail"] += 1
                        stats[a][dom] += 1
                        item = dict(r, prompt_ids=x, continuation_seed=seed(q, j))
                        tag = (a, dom == "Omni", bool(g["parseable"]))
                        if g["reward"] is not None and tag not in smoke:
                            smoke[tag] = item
                        else:
                            tasks[a].append(item)
            assert len(seen) == n and sum(
                questions[q]["domain"] == dom for q, j in by_arm[a]
            ) == n * len(seeds)
            print(a, dom, stats[a][dom])
    assert len(smoke) == 8 and by_arm["C2"].keys() == by_arm["G2"].keys()
    context = max(len(x) for p, x in prompts.values()) + 8192
    assert context <= read(MODEL / "config.json")["max_position_embeddings"]
    paired = {}
    for dom in [*DOMAINS, "Total"]:
        paired[dom] = Counter(
            ("both" if c and g else "C_only" if c else "G_only" if g else "neither")
            for k, c in by_arm["C2"].items()
            for g in [by_arm["G2"][k]]
            if dom == "Total" or questions[k[0]]["domain"] == dom
        )
    shards = {}
    for a, rs in tasks.items():
        for name, job in [("smoke", [r for k, r in smoke.items() if k[0] == a])] + [
            (f"{i:05}", rs[i : i + 96]) for i in range(0, len(rs), 96)
        ]:
            p = ROOT / "inputs" / f"{a}-{name}.json"
            materialize(p, job)
            shards[p.stem] = [len(job), sha(p)]
    n = sum(s[0] for s in shards.values())
    result = dict(
        sources=provenance,
        raw=raw,
        model={f.name: sha(f) for f in MODEL.glob("*.json")},
        protocol=sha(G / "protocol.json"),
        sample=SAMPLE,
        context=context,
        stats=stats,
        paired=paired,
        endings=endings,
        count=n,
        maximum=n * 4096,
        shards=shards,
        versions={k: meta.version(k) for k in ("transformers", "torch", "vllm")},
    )
    print({k: v for k, v in result.items() if k not in ("shards", "raw")})
    materialize(ROOT / "preflight.json", result)


if __name__ == "__main__":
    with lock(ROOT / "prepare.lock") as acquired:
        assert acquired
        prepare()
