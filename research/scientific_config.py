"""Resolve frozen data/locks at the edge. The scientific layer receives only values."""

from src.kbat.common import ROOT, read, check
from src.kbat.science.recipes import Recipe, I_METHODS
from research import records


def resolve(method, model="qwen3-4b", suite="level1", platform="lab", *, epochs=1):
    from src.kbat.unified.epochs import extend

    plan = extend(records.config(model, method, suite, platform), epochs)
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
    if cfg["epochs"] != 1:
        for k in ("steps", "epochs"):
            assembled[k] = cfg[k]
            sources[k].append("unified.epochs.extend")
    check(assembled == cfg, "uncatalogued recipe layer")
    for path, value in leaves(cfg):
        name = path.split(".")[0]
        reader, role = consumer(path, recipe)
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
            constraint="records.config + frozen plan equality",
            effective=(
                plan["model_config"][
                    {"logits_chunk": "effective_chunk", "rollout_concurrency": "wave"}[
                        name
                    ]
                ]
                if name in {"logits_chunk", "rollout_concurrency"}
                else value
            ),
        )


def consumer(path, r):
    """Catalogue actual sinks. Never use this table to drive the numerical path."""
    key = path.split(".")[0]
    sd = r.method in I_METHODS
    fixed = "代码常量，配置描述或校验"
    bound = "身份或协议校验，不直接驱动计算"
    actual = "执行读取"
    run = "stage0d_formal" if sd else "baseline.runtime"
    if r.method == "grpo" and key in (
        "loss_k",
        "cap",
        "teacher_limit",
        "forward_capacity",
        "wrapper",
        "kl_direction",
        "G_distill",
    ):
        return "core.prompt_pair / router_b.decide", "无蒸馏，教师字段不产生蒸馏损失"
    if key in {"adamw_betas", "eps", "lr", "weight_decay"}:
        return (
            run + ".loop → AdamW" + (" / state.schedule" if key == "lr" else ""),
            actual,
        )
    if key in {"sampling", "lora", "precision", "seed"}:
        if key == "sampling":
            return run + ".sampler / " + run + ".sample", (
                "上限由 sample 校验，sampler 固定"
                if path.endswith("max_new_tokens")
                else fixed
            )
        return run + ".setup", fixed
    if key in {"logits_chunk", "rollout_concurrency"}:
        entry = "isd_run.run" if sd else "baseline.execution.prepare"
        target = (
            ("KBAT_CHUNK → " + ("bikl.answer" if sd else "loss.update_question"))
            if key == "logits_chunk"
            else "KBAT_WAVE → engine.create"
        )
        return entry + " → " + target, "实际由执行入口设置环境变量"
    if key in {"wrapper", "teacher_limit", "forward_capacity", "context", "guidance"}:
        if sd:
            return "absorb.Policy.__init__/encode / stage0d_formal.sampler", (
                bound if key == "guidance" else fixed
            )
        return "core.prompt_pair / baseline.runtime.sampler", actual
    if key in {"cap", "loss_k"}:
        return (
            ("kernel.target / stage0d_formal.loop", fixed)
            if sd
            else ("baseline.loss.update_question → bounded_kl", "读取 common.json")
        )
    if key in {"batch", "rollout_seed", "G_route", "behavior"}:
        return run + ".sample / state.trajectory_key", actual
    if key in {"sample_devices", "train_devices"}:
        return run + ".launch", actual
    if key == "grpo":
        return (
            "router_b.decide"
            if path.split(".")[-1]
            in {"std_correction", "eps_after_std", "std_normalization"}
            else "grpo.policy / " + ("bikl.answer" if sd else "loss.update_question")
        ), fixed
    if key in {
        "G_distill",
        "route",
        "kl_direction",
        "normalization",
        "mask",
        "microbatch",
    }:
        return {
            "mask": "objectives.hidden",
            "microbatch": run + ".calculate",
            "normalization": "router_b.divisors / "
            + ("bikl.combine" if sd else "loss.update_question"),
            "route": "records.config / router_b.decide",
            "G_distill": "router_b.terms / decide",
            "kl_direction": "kernel.directions" if sd else "baseline.routing.jobs",
        }[key], (fixed if sd or key != "kl_direction" else actual)
    if key in {"clip_norm", "is_max", "entropy_beta", "ema_new", "sdpo_lambda"}:
        return {
            "clip_norm": (
                "bikl.clip / stage0d_formal.loop" if sd else "baseline.runtime.loop"
            ),
            "is_max": "kernel.ratio",
            "entropy_beta": "kernel.terms",
            "ema_new": "kernel.ema_update",
            "sdpo_lambda": "bikl.combine",
        }[key], ("旧后端固定，静态取锁定值" if key == "ema_new" else fixed if sd else actual)
    return {
        "arm": ("g8.decision" if sd else "baseline.routing.decision", actual),
        "initial": (run + ".loop / fingerprint", bound),
        "objective": (run + ".loop", actual if sd else bound),
        "reward_version": (run + ".loop / reward.receipt", bound),
        "steps": ("state.schedule", actual),
        "schedule": ("state.schedule", fixed),
        "optimizer": (run + ".loop", fixed),
        "dataset": ("loader.dataset", bound),
        "manifest_sha": ("loader.dataset", bound),
        "method_id": (run + ".loop / records.config", bound),
        "temperature": (
            "grpo.policy / log_softmax",
            "损失温度固定 1，采样另见 sampling",
        ),
        "epochs": ("records.config / loader.dataset", bound),
        **{
            k: ("records.config → scientific_id", bound)
            for k in ("version", "recipe_sha", "K_screen", "K_eval")
        },
    }[key]
