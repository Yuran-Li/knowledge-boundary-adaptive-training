"""Resolve frozen data/locks at the edge. The scientific layer receives only values."""

from src.kbat.common import ROOT, read, check
from src.kbat.science.recipes import Recipe, I_METHODS
from research import records


def resolve(method, model="qwen3-4b", suite="level1", platform="lab"):
    plan = records.config(model, method, suite, platform)
    return Recipe.resolve(plan), plan


def leaves(obj, prefix=""):
    for name, value in obj.items():
        path = prefix + "." + name if prefix else name
        if isinstance(value, dict):
            yield from leaves(value, path)
        else:
            yield path, value


def provenance(plan):
    recipe = Recipe.resolve(plan)
    model = plan["model"]
    cfg = plan["recipe"]
    layers = [("kbat1024/common", None), ("kbat1024/" + model, "train")]
    if recipe.method in I_METHODS:
        layers.append(("research/isdpo", None))
        if recipe.method == "isdpo-kbat":
            layers.append(("research/isdpo-kbat", None))
    else:
        layers.append(("kbat1024/" + recipe.method, None))
    sources = {}
    assembled = {}
    for filename, section in layers:
        name = "configs/" + filename + ".json"
        part = read(ROOT / name)
        if section:
            part = part[section]
        for k in part:
            sources.setdefault(k, []).append(name + ("#" + section if section else ""))
        assembled.update(part)
    if recipe.method not in I_METHODS:
        for k in ("method_id", "arm"):
            sources[k] = ["configs/kbat1024/" + model + ".json#run,arms → core.recipe"]
            assembled[k] = cfg[k]
    check(assembled == cfg, "uncatalogued recipe layer")
    for path, value in leaves(cfg):
        name = path.split(".")[0]
        reader, role = consumer(name, recipe)
        yield dict(
            path=path,
            value=value,
            source=sources[name],
            reader=reader,
            role=role,
            override=(
                "sealed, last whole field wins" if len(sources[name]) > 1 else "sealed"
            ),
            binding=plan["scientific_id"],
        )


def consumer(key, r):
    sd = r.method in I_METHODS
    if key in (
        "version",
        "recipe_sha",
        "K_screen",
        "K_eval",
        "manifest_sha",
        "dataset",
        "method_id",
        "behavior",
        "arm",
        "initial",
        "seed",
        "epochs",
        "route",
        "reward_version",
        "objective",
        "mask",
        "normalization",
        "precision",
        "optimizer",
        "schedule",
        "microbatch",
        "temperature",
    ):
        return (
            "records.config / core.recipe / dataset / trajectory_key",
            "identity or protocol guard; not a free control",
        )
    if key in (
        "loss_k",
        "cap",
        "kl_direction",
        "is_max",
        "entropy_beta",
        "ema_new",
        "sdpo_lambda",
        "grpo",
        "G_distill",
        "clip_norm",
        "guidance",
        "wrapper",
        "teacher_limit",
        "forward_capacity",
        "logits_chunk",
    ):
        fn = {
            "grpo": "router_b.decide + grpo.policy",
            "ema_new": "kernel.ema_update",
            "clip_norm": "clip_grad_norm_",
            "logits_chunk": "answer / update_question (KBAT_CHUNK, default 128)",
            "sdpo_lambda": "combine (unit sum)",
            "guidance": "Policy.encode / core.prompt_pair",
            "wrapper": "Policy.encode / core.prompt_pair",
            "teacher_limit": "Policy.encode / core.prompt_pair",
            "forward_capacity": "Policy.encode / core.prompt_pair",
            "G_distill": "router_b.terms",
            "is_max": "kernel.ratio",
            "entropy_beta": "kernel.terms",
        }.get(key, "kernel.target / directions" if sd else "loss.bounded_kl")
        role = "locked algorithm constant or branch guard"
        if r.method == "grpo" and key not in ("grpo", "clip_norm", "logits_chunk"):
            role = "inactive: no distillation"
        return fn, role
    if key in ("steps", "lr", "eps", "weight_decay", "adamw_betas"):
        return "loop → AdamW / state.schedule", "optimizer or schedule"
    return {
        "batch": "loop / trajectory_key",
        "G_route": "sample / bind",
        "lora": "setup",
        "sampling": "sampler",
        "train_devices": "launch",
        "sample_devices": "launch",
        "rollout_seed": "sample",
        "rollout_concurrency": "sampler",
        "context": "setup / sampler",
    }[key], "execution contract"
