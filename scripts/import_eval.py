"""Build immutable benchmark versions and independent generation banks."""

import shutil, json, orjson, zstandard
from collections import defaultdict
from pathlib import Path
from src.kbat.common import read, lines, sha, check, js, digest, write
from src.kbat.handoff import WEIGHT, CONFIG, identity, check_adapter
from src.kbat.evaluation.protocol import (
    SIZES,
    roster,
    config,
    requests,
    generation,
    score_key,
    validate,
)


def compact(x):
    return digest(
        (
            x
            if isinstance(x, str)
            else json.dumps(
                x, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
        ).encode()
    )


def dump(p, rows):
    write(p, "".join(js(x) + "\n" for x in rows))


def benchmarks(a, publish, seal):
    from tokenizers import Tokenizer

    f, e, m, o = a.formal, a.external, a.math, a.omni
    for root, complete in [
        (f, f.parent / "COMPLETE.json"),
        (m, m / "COMPLETE.json"),
        (o, o / "COMPLETE.json"),
    ]:
        seals = seal(root, complete)
        for k in (
            [
                "evaluation/requests.jsonl",
                "evaluation/mapping.jsonl",
                "verified400.jsonl",
            ]
            if root == f
            else [
                "protocol.json",
                "data/requests.jsonl",
                "data/roster.jsonl" if root == m else "data/questions.json",
            ]
        ):
            check(sha(root / k) == seals[k], "sealed roster " + k)
    ep = read(e / "protocol.json")
    check(
        sha(e / "protocol.json") == read(f / "evaluation/binding.json")["release"],
        "external protocol",
    )
    for k, v in ep["files"].items():
        check(sha(e / k) == v, "external " + k)
    tok = Tokenizer.from_file(str(a.base / "tokenizer.json"))
    tok.no_padding()
    tok.no_truncation()
    data = defaultdict(dict)
    gold = defaultdict(dict)
    templates = {b: ep["rendered"] for b in SIZES}
    templates["Verified400"] = ep["rendered"].replace(
        "Put the final", "Put a single final"
    )
    templates["Legacy"] = read(o / "protocol.json")["generation"]["H"]["template"]

    def add(b, i, q, target, **meta):
        prompt = tok.encode(
            templates[b].replace("{question}", q), add_special_tokens=False
        ).ids
        check(i not in data[b], "duplicate question")
        data[b][i] = dict(
            id=i,
            bench=b,
            problem=q,
            cap=SIZES[b][2],
            prompt=prompt,
            seeds=[None] * SIZES[b][1],
            **meta,
        )
        gold[b][i] = target

    def slot(b, i, j, seed, prompt):
        r = data[b][i]
        check(
            r["seeds"][j] in (None, seed) and r["prompt"] == prompt, "prompt/seed " + b
        )
        r["seeds"][j] = seed

    train = list(lines(a.dest / "data/train/verified_zero_400/v1/train.jsonl"))
    for r, z in zip(lines(f / "verified400.jsonl"), train, strict=True):
        check(
            r["problem"] == z["problem"] and r["id"] == z["id"],
            "training vs evaluation",
        )
        add(
            "Verified400",
            r["id"],
            r["problem"],
            [r["verified_gold"], r["aliases"]],
            order=r["order"],
        )
    meta = {x["id"]: x for x in lines(e / "manifest.jsonl")}
    targets = {x["id"]: x["raw_gold"] for x in lines(e / "scoring/targets.jsonl")}
    for r in lines(e / "scoring/active_questions.jsonl"):
        i = r["id"]
        z = meta[i]
        if z["bench"] != "MATH500":
            add(
                z["bench"],
                i,
                r["question"],
                targets[i],
                flags=z["flags"],
                source_id=z["canonical_id"],
            )
    mp = read(m / "protocol.json")
    source = Path(mp["source"])
    check(sha(source) == mp["dataset_sha"], "MATH-500 source")
    for r, z in zip(lines(source), lines(m / "data/roster.jsonl"), strict=True):
        i = z["id"]
        check(
            compact(r["problem"]) == z["question_sha"]
            and i == "MATH500/" + r["unique_id"],
            "MATH-500 mapping",
        )
        add(
            "MATH500",
            i,
            r["problem"],
            r["answer"],
            pilot=z["pilot"],
            flags=meta[i]["flags"],
            source_id=r["unique_id"],
        )
        if z["pilot"]:
            check(targets[i] == r["answer"], "pilot gold")
    for x, z in zip(
        lines(f / "evaluation/requests.jsonl"),
        lines(f / "evaluation/mapping.jsonl"),
        strict=True,
    ):
        check(x["key"] == z["key"], "slot mapping")
        slot(z["bench"], z["id"], z["draw"], x["seed"], x["prompt_token_ids"])
    prompts = read(m / "data/prompts.json")
    for z in lines(m / "data/requests.jsonl"):
        if z["cell"] == "B0":
            slot("MATH500", z["id"], z["draw"], z["seed"], prompts[z["id"]])
    questions = read(o / "data/questions.json")
    for z in lines(o / "data/requests.jsonl"):
        if z["cell"] != "IH":
            continue
        i = z["id"]
        r = questions[i]
        if not z["draw"]:
            add("Legacy", i, r["text"], [r["gold"], r["review"]], eligible=r["oldmask"])
        slot("Legacy", i, z["draw"], z["seed"], r["prompt_token_ids"])
    check(sum(x["eligible"] for x in data["Legacy"].values()) == 88, "legacy mask")
    for b, (n, k, cap) in SIZES.items():
        rows = list(data[b].values())
        check(
            len(rows) == n and all(None not in r["seeds"] for r in rows),
            "incomplete roster " + b,
        )

        def build(p):
            dump(p / "roster.jsonl", rows)
            write(p / "targets.json", gold[b])
            if b in ["Omni", "MATH500"]:
                source = o if b == "Omni" else m
                shutil.copyfile(source / "overlap.csv", p / "overlap.csv")
            write(
                p / "manifest.json",
                dict(
                    version=1,
                    bench=b,
                    count=n,
                    K=k,
                    cap=cap,
                    template=templates[b],
                    sources={d.name: sha(d / "protocol.json") for d in [f, e, o, m]},
                    files={x.name: sha(x) for x in p.iterdir()},
                ),
            )

        publish(a.dest, "data/benchmarks/" + b + "/v1", build)


def migrate(a, publish, seal, copy):
    if a.stage == "benchmarks":
        return benchmarks(a, publish, seal)
    if a.stage == "dependencies":
        for name, src in [("090", a.external / "vendor"), ("080", a.verifier)]:

            def build(p):
                for x in src.iterdir():
                    if x.is_dir() and x.name not in ("bin", "__pycache__"):
                        shutil.copytree(
                            x,
                            p / x.name,
                            ignore=shutil.ignore_patterns(
                                "__pycache__", "*.pyc", "tests"
                            ),
                        )
                write(
                    p / "distribution.json",
                    {
                        str(x.relative_to(p)): sha(x)
                        for x in p.rglob("*")
                        if x.is_file()
                    },
                )

            publish(a.dest, "third_party/mv" + name, build)
        return
    import_bank(a, publish, seal, copy)


class Bank:
    def __init__(self, p, root):
        self.pack = (p / "answers.zst").open("wb")
        self.index = (p / "slots.jsonl").open("wb")
        self.z = zstandard.ZstdCompressor(level=1)
        self.ids = {}
        self.keys = set()
        self.cfg = config("full")
        self.rows = {r["id"]: r for b in SIZES for r in roster(b, root)}
        self.slots = {
            (r["id"], j): x
            for r in self.rows.values()
            for j, x in enumerate(requests(r, self.cfg))
        }

    def add(self, model, i, j, seed, y, g, raw=None, review=None, views=None):
        r = self.rows[i]
        x = self.slots[i, j]
        check(
            x["seed"] == seed and g["id"] == i and g["draw"] == j, "generation mapping"
        )
        key = generation(model, x)
        check(key not in self.keys, "duplicate generation")
        self.keys.add(key)
        eos = validate(y, x["cap"])
        check(
            eos == g["eos"] and len(y["token_ids"]) == g.get("tokens", g.get("length")),
            "termination or length",
        )
        answer = {
            k: y.get(k) for k in ["text", "token_ids", "finish_reason", "stop_reason"]
        }
        payload = orjson.dumps(answer)
        output = digest(payload)
        if output not in self.ids:
            block = self.z.compress(payload)
            self.ids[output] = (self.pack.tell(), len(block))
            self.pack.write(block)
        record = dict(
            key=key,
            weight=model["weight_id"],
            id=i,
            draw=j,
            seed=seed,
            output=output,
            span=self.ids[output],
            score_key=score_key(key, output, r, self.cfg),
            correct=g["correct"],
            parsed=g["parsed"],
            status=g["status"],
            tokens=len(y["token_ids"]),
            eos=eos,
            truncated=not eos,
            finish=y["finish_reason"],
            raw_correct=(raw or g)["correct"],
            review=g.get("review_sha"),
        )
        self.index.write(orjson.dumps(record) + b"\n")

    def close(self):
        self.pack.close()
        self.index.close()


def import_bank(a, publish, seal, copy):
    root = getattr(a, a.stage)
    seals = seal(
        root,
        (
            root.parent / "COMPLETE.json"
            if a.stage == "formal"
            else root / "COMPLETE.json"
        ),
    )

    def src(name):
        p = root / name
        check(sha(p) == seals[str(name)], "source digest " + str(name))
        return p

    mapping = read(a.dest / "models/formal400/mapping.json")
    if a.stage != "formal":
        models = read(src("models.json"))
        old = models["O" if a.stage == "omni" else "O461"]
        files = {WEIGHT: old["adapter_sha"], CONFIG: old["adapter_config"]}
        mapping["O461"] = dict(
            model_key=old["model_key"], files=files, weight_id=identity(files)
        )

        def old_adapter(p):
            for k, v in files.items():
                copy(Path(old["adapter"]) / k, p / k, v)
            check_adapter(p)
            write(p / "receipt.json", mapping["O461"])

        publish(a.dest, "models/opsd461", old_adapter)

    def build(p):
        bank = Bank(p, a.dest)
        if a.stage == "formal":
            formal(bank, src, mapping, p, copy, seals)
        elif a.stage == "math":
            math_bank(bank, src, mapping, p)
        else:
            omni_bank(bank, src, mapping, p)
        bank.close()
        check(
            len(bank.keys) == {"formal": 63360, "math": 13600, "omni": 14400}[a.stage],
            "bank count",
        )
        write(
            p / "seal.json",
            dict(
                count=len(bank.keys),
                source=sha(root / "CHECKSUMS.sha256"),
                files={x.name: sha(x) for x in p.iterdir()},
            ),
        )
        print("slots", len(bank.keys), "distinct outputs", len(bank.ids))

    publish(a.dest, "cache/eval/" + a.stage + "/v1", build)


def formal(bank, src, mapping, p, copy, seals):
    bind = read(src("evaluation/binding.json"))
    check(
        bind["decoding"] == bank.cfg["decoding"] and bind["maxlen"] == 17245, "decoding"
    )
    plan = list(lines(src("evaluation/requests.jsonl")))
    roster = list(lines(src("evaluation/mapping.jsonl")))
    for k in [
        "evaluation/ratings.jsonl",
        "method_scores.csv",
        "question_scores.csv",
        "evaluation/mapping.jsonl",
    ]:
        copy(src(k), p / Path(k).name, seals[k])
    ratings = {(z["arm"], z["key"]): z for z in lines(p / "ratings.jsonl")}
    with (p / "adjudication.jsonl").open("wb") as reviews, (p / "original.jsonl").open(
        "wb"
    ) as original:
        for arm, model in mapping.items():
            d = "evaluation/" + arm + "/"
            receipt = read(src(d + "generated.json"))
            check(
                receipt["model_key"]
                == bind["models"][arm]["model_key"]
                == model["model_key"],
                "historical loading",
            )
            for name, h in sorted(receipt["files"].items()):
                f = src(d + "outputs/" + name + ".jsonl")
                check(sha(f) == h, "fragment digest")
                grades = lines(src(d + "scores/" + name + ".jsonl"))
                for n, (line, g) in enumerate(
                    zip(f.open("rb"), grades, strict=True), int(name) * 32
                ):
                    y = orjson.loads(line)
                    m = roster[n]
                    x = plan[n]
                    z = ratings.pop((arm, m["key"]))
                    check(
                        y["key"] == g["key"] == x["key"] == m["key"]
                        and y["model_key"] == z["model_key"] == model["model_key"]
                        and y["arm"] == arm,
                        "arm/key",
                    )
                    check(
                        y["prompt_sha"] == digest(x["prompt_token_ids"])
                        and y["seed"] == x["seed"] == z["seed"]
                        and y["cap"] == x["cap"],
                        "prompt or sampling",
                    )
                    check(
                        y["cache"] == digest([bind, arm, x]) == g["cache"] == z["cache"]
                        and digest(line.rstrip()) == g["sha"] == z["sha"],
                        "answer binding",
                    )
                    check(
                        g["correct"] == z["raw_correct"]
                        and g["parsed"] == z["raw_parsed"]
                        and g["finish"] == y["finish_reason"]
                        and z["finish"] == g["finish"],
                        "original grade",
                    )
                    original.write(orjson.dumps(g) + b"\n")
                    if z["review_sha"]:
                        file = src("evaluation/blind/reviews/" + z["ticket"] + ".json")
                        check(sha(file) == z["review_sha"], "review")
                        reviews.write(orjson.dumps([z["ticket"], read(file)]) + b"\n")
                    bank.add(model, m["id"], m["draw"], x["seed"], y, z, g)
            print("verified", arm, len(bank.keys), flush=True)
    check(not ratings, "unused ratings")


def math_bank(bank, src, mapping, p):
    models = read(src("models.json"))
    proto = read(src("protocol.json"))["generation"]
    check(
        proto["decoding"] == bank.cfg["decoding"] and proto["maxlen"] == 17245,
        "MATH execution",
    )
    count = 0
    with (p / "views.jsonl").open("wb") as out:
        for x in lines(src("data/requests.jsonl")):
            a = x["cell"]
            m = mapping[a]
            i = x["id"]
            r = bank.rows[i]
            check(
                x["model_key"] == models[a]["model_key"] == m["model_key"]
                and x["prompt_sha"] == compact(r["prompt"])
                and x["protocol_key"] == compact(proto),
                "MATH binding",
            )
            check(x["seed"] == r["seeds"][x["draw"]], "MATH seed")
            rel = f"{a}/{x['index']:05}.json"
            grades = read(src("scores/" + rel))
            g = grades[-1]
            check(g["key"] == x["key"] and g["budget"] == 16384, "MATH score binding")
            out.write(orjson.dumps(grades) + b"\n")
            if r["pilot"] and a != "O461":
                count += 1
                continue
            y = read(src("raw/" + rel))
            check(
                all(y[k] == v for k, v in x.items())
                and y["actual_prompt_sha"] == x["prompt_sha"]
                and g["token_sha"] == compact(y["token_ids"])
                and g["text_sha"] == compact(y["text"]),
                "MATH output",
            )
            bank.add(m, i, x["draw"], x["seed"], y, g)
    check(count == 2400, "pilot reuse")


def omni_bank(bank, src, mapping, p):
    models = read(src("models.json"))
    xs = {x["key"]: x for x in lines(src("data/requests.jsonl"))}
    with (p / "views.jsonl").open("wb") as out:
        for cell, arm in [
            ("IH", "B0"),
            ("OH", "O461"),
            ("VH", "B1"),
            ("ON", "O461"),
            ("IN", "B0"),
            ("VN", "B1"),
        ]:
            m = mapping[arm]
            cap = 4096 if cell.endswith("H") else 16384
            count = 800 if cap == 4096 else 12000
            for n in range(0, count, 64 if cap == 4096 else 32):
                grades = list(lines(src(f"grades/{cell}/{n:05}.jsonl")))
                raw = {}
                for g in grades:
                    x = xs[g["key"]]
                    i = x["id"]
                    j = x["draw"]
                    r = bank.rows[i]
                    check(
                        x["model_key"] == m["model_key"] == models[cell[0]]["model_key"]
                        and x["seed"] == r["seeds"][j]
                        and x["prompt_sha"] == compact(r["prompt"]),
                        "Omni binding",
                    )
                    out.write(
                        orjson.dumps(
                            {
                                k: v
                                for k, v in g.items()
                                if k not in ("source", "grade_file")
                            }
                        )
                        + b"\n"
                    )
                    if g["budget"] != cap or cell in ("IN", "VN"):
                        continue
                    if cell in ("IH", "OH"):
                        if g["source"] not in raw:
                            raw[g["source"]] = list(lines(g["source"]))
                        y = raw[g["source"]][g["line"] - 1]
                    else:
                        y = read(src(f"raw/{cell}/{x['index']:05}.json"))
                        check(
                            y["actual_prompt_sha"] == x["prompt_sha"]
                            and y["model_key"] == x["model_key"],
                            "Omni loaded",
                        )
                    check(
                        compact(y) == g["raw_sha"]
                        and compact(y["token_ids"]) == g["token_sha"]
                        and compact(y["text"]) == g["text_sha"],
                        "Omni answer",
                    )
                    bank.add(m, i, j, x["seed"], y, g)
