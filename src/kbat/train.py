import random
from .common import ROOT, read, sha, digest, write, check, lines, local, commit
from .handoff import export, validate_base, BASE, CONFIG, WEIGHT
from .methods import method

DATA = "verified_zero_400/v1"
LOCK = "4308eed4711af4bc62392dc81bd40f5f69e2bf5280a136f339677ceb2597b9f1"
HISTORY = ROOT / "models/formal400"
BASELINES = read(ROOT / "configs/baselines.json")


def dataset(cfg, root=ROOT):
    from .budget import order_for, custom_rows

    if cfg["dataset"] == DATA:
        rows, frozen, files = frozen_dataset(cfg, root)
        if (cfg["seed"], cfg["batch"], cfg["epochs"]) == (42, 8, 2):
            return rows, frozen[: cfg.get("max_steps", len(frozen))], files
    else:
        check("data_sha256" in cfg, "dataset version")
        rows, files = custom_rows(cfg, root)
    return rows, order_for(rows, cfg), files


def frozen_dataset(cfg, root=ROOT):
    check(cfg["dataset"] == DATA and cfg["manifest_sha"] == LOCK, "dataset version")
    p = local(root, "data/train/" + DATA)
    m = local(p, "manifest.json")
    check(sha(m) == LOCK, "manifest digest")
    d = read(m)
    check(
        d["dataset"] == DATA
        and set(d["files"]) == {"train.jsonl", "order.json", "answers.jsonl"},
        "members",
    )
    for k, v in d["files"].items():
        check(sha(local(p, k)) == v, "member digest " + k)
    rows = list(lines(p / "train.jsonl"))
    order = read(p / "order.json")
    check(
        len(rows) == len({r["id"] for r in rows}) == 400 and len(order) == 100, "roster"
    )
    check(
        all(set(r) == {"id", "problem", "verified_solution"} for r in rows), "whitelist"
    )
    rng = random.Random(42)
    for epoch in range(2):
        ids = list(range(400))
        rng.shuffle(ids)
        for n in range(50):
            i = epoch * 50 + n
            b = ids[n * 8 : n * 8 + 8]
            check(
                order[i]
                == dict(
                    epoch=epoch + 1, index=b, ids=[rows[j]["id"] for j in b], step=i + 1
                ),
                "order",
            )
    return rows, order, d["files"]


def plan(arm, delta=None):
    path = ROOT / "configs/train" / f"{arm}.json"
    check(
        arm in ("B1", "B2"),
        "baseline",
    )
    base = read(path)
    check(
        sha(path) == read(ROOT / "configs/train/pins.json")[arm],
        "baseline config digest",
    )
    delta = {} if delta is None else delta
    check(isinstance(delta, dict), "delta must be a JSON object")
    check(set(delta) <= {"changes", "allow"}, "delta fields")
    changes = delta.get("changes", {})
    check(
        isinstance(changes, dict) and isinstance(delta.get("allow", []), list),
        "delta types",
    )
    diff = {k: [base.get(k), v] for k, v in changes.items() if base.get(k) != v}
    for k in diff:
        check(k in delta.get("allow", []), "undeclared " + k)
    hardware = {"train_devices", "sample_devices"}
    check(set(diff) <= hardware | {"lr", "guidance", "method_id"}, "unsupported change")
    cfg = base | changes
    check(type(cfg["lr"]) in (int, float), "learning rate type")
    check(
        0 < cfg["lr"] < 1
        and cfg["method_id"]
        and (not (diff.keys() - hardware) or "method_id" in diff),
        "new method_id and valid lr required",
    )
    check(
        (
            (isinstance(cfg["guidance"], str) and bool(cfg["guidance"]))
            if arm == "B1"
            else cfg["guidance"] is None
        ),
        "guidance",
    )
    check(
        type(cfg["lr"]) in (float, int) and isinstance(cfg["method_id"], str),
        "method and learning rate types",
    )
    policy = method(cfg)
    n = cfg["train_devices"]
    m = cfg["sample_devices"]
    check(
        type(n) == type(m) == int
        and n in [1, 2, 4]
        and (m in [1, 2, 4] if policy.online else m == 0),
        "topology",
    )
    rows, order, files = dataset(cfg)
    return dict(
        config=cfg,
        source=arm,
        delta=delta,
        code=commit(),
        base=BASE,
        files=files,
        steps=len(order),
        presentations=sum(len(b["ids"]) for b in order),
        online=len(order) * cfg["batch"] * (cfg["G_distill"] or 0),
        accumulation=cfg["batch"] * (cfg["G_distill"] or 1) // n,
        logical={k: v for k, v in diff.items() if k not in hardware},
        hardware={k: v for k, v in diff.items() if k in hardware},
        config_sha=digest(cfg),
    )


def audit():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(validate_base(True)), local_files_only=True)
    a, b = [plan(arm) for arm in ("B1", "B2")]
    rows, order, files = dataset(a["config"])
    refs = read(HISTORY / "inputs.json")
    check(
        sha(HISTORY / "inputs.json") == read(HISTORY / "B1/recipe.json")["input"]
        and order == read(HISTORY / "batches.json"),
        "reference",
    )
    for i, (r, z) in enumerate(zip(rows, refs, strict=True)):
        x, h = method(a["config"]).encode(tok, r)
        xx, y = method(b["config"]).encode(tok, r)
        check(
            x == xx
            and z
            == dict(
                i=i,
                id=r["id"],
                problem=digest(r["problem"].encode()),
                expert=digest(r["verified_solution"].encode()),
                prompt=digest(x),
                teacher=digest(h),
                target=digest(y),
                x=len(x),
                h=len(h),
                y=len(y),
            ),
            "frozen encoding",
        )
    seq = [
        (rows[j]["id"], refs[j]["expert"]) for batch in order for j in batch["index"]
    ]
    total = sum(refs[j]["y"] for batch in order for j in batch["index"])
    ledger = {}
    for arm in ("B1", "B2"):
        rec = read(HISTORY / arm / "receipt.json")
        check(
            rec["ordered_experts"] == digest(seq)
            and rec["effective_tokens"]
            == (2937139 if arm == "B1" else total)
            == (2937139 if arm == "B1" else 500980),
            "ledger",
        )
        ledger[arm] = rec["effective_tokens"]
    return dict(
        rows=len(rows),
        positions=len(seq),
        ordered=digest(seq),
        encoded=digest(refs),
        ledger=ledger,
        plans=[a, b],
    )


def diff_markdown(result):
    rows = [
        "# 训练配置对照",
        f"基线 {result['source']}，提交 `{result['code']}`，数据 `{result['config'].get('manifest_sha',result['config'].get('data_sha256'))}`。",
        "|字段|基线|解析值|类别|",
        "|---|---|---|---|",
    ]
    for k, v in result["config"].items():
        category = (
            "硬件"
            if k in result["hardware"]
            else "主动干预" if k in result["logical"] else "一致"
        )
        before = (result["hardware"] | result["logical"]).get(k, [v])[0]
        rows.append(f"|{k}|{before}|{v}|{category}|")
    if "budget" in result:
        b = result["budget"]
        rows += [
            "",
            f"每步 {b['global_prompt_batch_size']} 题，监督 {b['supervised_sequences_per_update']} 条，累积 {b['gradient_accumulation_steps']} 次。计划共 {b['optimizer_steps']} 步，{b['prompt_exposures']} 题次，在线生成 {b['rollout_generations']} 条。",
        ]
    if "smoke" in result:
        rows.append(
            "|执行范围|100 步|先 2 步，进程退出后续训至第 3 步|工程验收，保持原学习率与调度|"
        )
    if "parent" in result:
        rows.append(f"|分叉父模型|基座|{result['parent']}|初态改变|")
    return "\n".join(rows) + "\n"


def historical(arm, out):
    v = BASELINES[arm]
    d = HISTORY / arm
    if arm == "O461":
        return export(
            out,
            adapter=ROOT / "models/opsd461",
            source="phase2/full_solution_opsd",
            code="24bf1e2e198f1397f7c76a46fd964f07e0d4c9d85ce55370281df12b7e6d7333",
            **{k: v[k] for k in ["run_id", "method_id", "steps", "config_sha"]},
        )
    if arm != "B0":
        check(
            sha(d / "recipe.json") == v["config_sha"]
            and read(d / "receipt.json")["files"] == v["files"]
            and read(d / "receipt.json")["updates"] == 100,
            "historical receipt",
        )
    res = export(
        out,
        adapter=d if v["files"] else None,
        source="verified-zero500-v1/formal400",
        code=digest(read(HISTORY / "versions.json")),
        **{k: v[k] for k in ["run_id", "method_id", "steps", "config_sha"]},
    )
    check(all(res[k] == val for k, val in v.items()), "baseline export")
    return res


def save_model(folder, save_adapter, metadata):
    folder.mkdir(parents=True, exist_ok=False)
    save_adapter(folder)
    return export(folder / "model.json", adapter=folder, **metadata)


def tiny(folder, name, seed):
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(seed)
    a = torch.nn.Parameter(torch.randn(1, 2560))
    b = torch.nn.Parameter(torch.zeros(4096, 1))
    opt = torch.optim.AdamW([a, b], lr=0.001)
    ((a.mean() + b.mean() - 1) ** 2).backward()
    opt.step()

    def save(p):
        prefix = "base_model.model.model.layers.0.self_attn.q_proj.lora_"
        save_file(
            {prefix + "A.weight": a.detach(), prefix + "B.weight": b.detach()},
            str(p / WEIGHT),
        )
        write(
            p / CONFIG,
            dict(
                base_model_name_or_path=BASE["id"],
                revision=BASE["revision"],
                peft_type="LORA",
                task_type="CAUSAL_LM",
                r=1,
                lora_alpha=2,
                target_modules=["q_proj"],
                bias="none",
            ),
        )

    return save_model(
        folder,
        save,
        dict(
            method_id=name,
            run_id=folder.name,
            steps=1,
            source="synthetic-cpu",
            config_sha=digest(dict(seed=seed, lr=0.001)),
        ),
    )
