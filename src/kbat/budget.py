"""Question budgets, order, and step semantics shared by CPU plans and runtime."""

import copy, random, re, math
from .common import ROOT, local, check, digest, sha, lines, read
from .methods import method, GUIDANCE
from .options import output_root


def data_file(name, root=ROOT):
    check(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*/v[1-9][0-9]*", name),
        "dataset must be NAME/vN",
    )
    return local(root, "data/train/" + name + "/train.jsonl")


def custom_rows(cfg, root):
    p = data_file(cfg["dataset"], root)
    check(sha(p) == cfg["data_sha256"], "custom dataset digest")
    rows = list(lines(p))
    fields = {"id", "problem", "verified_solution"}
    check(
        rows
        and all(
            isinstance(r, dict)
            and set(r) == fields
            and all(isinstance(v, str) and v.strip() for v in r.values())
            for r in rows
        ),
        "expected nonempty strings: id, problem, verified_solution",
    )
    check(len({r["id"] for r in rows}) == len(rows), "duplicate question id")
    return rows, {"train.jsonl": cfg["data_sha256"]}


def order_for(rows, cfg):
    n = len(rows)
    batch = cfg["batch"]
    check(n % batch == 0, "global_batch_size must divide dataset size exactly")
    bound = n // batch * cfg["epochs"]
    steps = min(bound, cfg.get("max_steps", bound))
    rng = random.Random(cfg["seed"])
    order = []
    for epoch in range(1, cfg["epochs"] + 1):
        ix = list(range(n))
        rng.shuffle(ix)
        for j in range(0, n, batch):
            part = ix[j : j + batch]
            order.append(
                dict(
                    epoch=epoch,
                    step=len(order) + 1,
                    index=part,
                    ids=[rows[i]["id"] for i in part],
                )
            )
            if len(order) == steps:
                return order
    return order


def resolve(result, opts, run=None, smoke=False):
    from .train import DATA, dataset

    cfg = copy.deepcopy(result["config"])
    arm = result["source"]
    online = arm == "B1"
    base = read(ROOT / f"configs/train/{arm}.json")
    mapping = dict(
        learning_rate="lr",
        global_batch_size="batch",
        epochs="epochs",
        max_steps="max_steps",
        weight_decay="weight_decay",
        max_grad_norm="clip_norm",
        warmup_steps="warmup_steps",
        lr_scheduler="schedule",
        checkpoint_interval="checkpoint_interval",
        seed="seed",
        train_gpus="train_devices",
        method_id="method_id",
        dataset="dataset",
        max_prompt_length="max_prompt_length",
    )
    b1 = dict(
        rollout_batch_size="rollout_batch_size",
        rollout_gpus="sample_devices",
        group_size="G_distill",
        rollout_seed="rollout_seed",
        guidance="guidance",
    )
    sampling = {"temperature", "top_p", "top_k", "max_new_tokens"}
    check(
        online or not (opts.keys() & (b1.keys() | sampling)),
        "rollout, guidance and sampling options require B1",
    )
    for k, target in (mapping | b1).items():
        if k in opts:
            cfg[target] = opts[k]
    if "lora_alpha" in opts:
        cfg["lora"]["alpha"] = opts["lora_alpha"]
    for k in sampling & opts.keys():
        cfg["sampling"][k] = opts[k]
    b, n, m = cfg["batch"], cfg["train_devices"], cfg["sample_devices"]
    check(
        n in (1, 2, 4) and (m in (1, 2, 4) if online else m == 0),
        "invalid GPU topology",
    )
    check(
        0 < b <= 32 and b % n == 0,
        "global_batch_size must be 1..32 and divisible by train_gpus",
    )
    check(
        cfg["epochs"] > 0
        and cfg.get("max_steps", 1) > 0
        and cfg.get("checkpoint_interval", 1) > 0,
        "epochs, max_steps and checkpoint_interval must be positive",
    )
    check(
        0 <= cfg["seed"] < 2**32 and 0 < cfg["lora"]["alpha"] <= 65536,
        "seed or LoRA alpha",
    )
    check(
        0 < cfg["lr"] < 1
        and 0 <= cfg["weight_decay"] < 1
        and 0 < cfg["clip_norm"] < math.inf,
        "learning_rate, weight_decay or max_grad_norm",
    )
    check(
        cfg["schedule"] in ("constant", "linear"),
        "lr_scheduler must be constant or linear",
    )
    check(0 < cfg.get("max_prompt_length", 1) <= 262144, "max_prompt_length")
    check(cfg["epochs"] <= 10000, "epochs must not exceed 10000")
    if online:
        s = cfg["sampling"]
        check(cfg["guidance"] in GUIDANCE, "unknown guidance")
        check(
            1 <= cfg["G_distill"]
            and b * cfg["G_distill"] <= 32
            and b * cfg["G_distill"] % m == 0,
            "group_size must be positive, B*G <= 32 and divisible by rollout_gpus",
        )
        check(
            1 <= cfg.get("rollout_batch_size", 1) <= b * cfg["G_distill"] // m,
            "rollout_batch_size must fit each sampler shard",
        )
        check(
            0 <= cfg["rollout_seed"] < 2**32
            and 1e-4 <= s["temperature"] < math.inf
            and 0 < s["top_p"] <= 1
            and (s["top_k"] == -1 or 1 <= s["top_k"] <= 151936),
            "invalid sampling parameters",
        )
        check(
            0 < s["max_new_tokens"] < 8192, "max_new_tokens must be between 1 and 8191"
        )
    if cfg["dataset"] != DATA:
        cfg.pop("manifest_sha")
        cfg["data_sha256"] = sha(data_file(cfg["dataset"]))
    rows, order, files = dataset(cfg)
    cfg["steps"] = len(order)
    if online:
        check(
            cfg["rollout_seed"] + cfg["steps"] * b * cfg["G_distill"] <= 2**32,
            "rollout seed range",
        )
    check(
        0 <= cfg.get("warmup_steps", 0) < cfg["steps"],
        "warmup_steps must be smaller than optimizer steps",
    )
    if (
        cfg["dataset"] != DATA
        or "max_prompt_length" in opts
        or "max_new_tokens" in opts
        or cfg["guidance"] != base["guidance"]
    ):
        from .handoff import validate_base
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            str(validate_base(True)), local_files_only=True
        )
        policy = method(cfg)
        for row in rows:
            policy.encode(tok, row)
    hardware = {"train_devices", "sample_devices"}
    if (
        any(v != base.get(k) for k, v in cfg.items() if k not in hardware)
        and cfg["method_id"] == base["method_id"]
    ):
        check("method_id" not in opts, "changed recipe cannot reuse baseline method_id")
        cfg["method_id"] = "study/" + arm + "-" + digest(cfg)[:12]
    check(
        cfg["method_id"]
        != read(ROOT / ("configs/train/" + ("B2" if online else "B1") + ".json"))[
            "method_id"
        ],
        "wrong baseline method_id",
    )
    diff = {
        k: [base.get(k), cfg.get(k)]
        for k in cfg.keys() | base.keys()
        if cfg.get(k) != base.get(k)
    }
    if smoke:
        check(not (diff.keys() - hardware), "smoke only permits topology changes")
    total = cfg["steps"]
    group = cfg["G_distill"]
    supervised = b * (group or 1)
    name = opts.get("run_name", run)
    directory = output_root(opts, "train") / (run or "<run_id>")
    check(directory.resolve() == directory, "training output path alias")
    budget = dict(
        method=cfg["method_id"],
        model=result["base"]["id"],
        dataset=cfg["dataset"],
        questions=len(rows),
        epochs=cfg["epochs"],
        steps_per_epoch=len(rows) // b,
        global_prompt_batch_size=b,
        group_size=group,
        responses_per_update=supervised if online else 0,
        supervised_sequences_per_update=supervised,
        prompt_exposures=b * total,
        rollout_generations=supervised * total if online else 0,
        optimizer_steps=total,
        micro_batch_size_per_gpu=1,
        gradient_accumulation_steps=supervised // n,
        train_gpus=n,
        data_parallel_size=n,
        tensor_parallel_size=1,
        rollout_gpus=m,
        rollout_batch_per_gpu=(
            cfg.get("rollout_batch_size", supervised // m) if m else None
        ),
        lr=cfg["lr"],
        scheduler=cfg["schedule"],
        scheduler_steps=total,
        warmup_steps=cfg.get("warmup_steps", 0),
        checkpoint_interval=cfg.get("checkpoint_interval"),
        rolling_state_interval=1,
        retained_epoch_interval=1,
        teacher="frozen B0, adapter disabled" if online else None,
        guidance=cfg["guidance"],
        objective=cfg["objective"],
        normalization=cfg["normalization"],
        sampling=cfg["sampling"],
        output_directory=str(directory),
        run_id=run,
        run_name=name,
        order_sha256=digest(order),
    )
    result.update(
        config=cfg,
        config_sha=digest(cfg),
        steps=total,
        files=files,
        presentations=b * total,
        online=budget["rollout_generations"],
        accumulation=supervised // n,
        budget=budget,
        hardware={k: v for k, v in diff.items() if k in hardware},
        logical={k: v for k, v in diff.items() if k not in hardware},
    )
    return result
