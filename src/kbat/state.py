from .common import check, digest


def rate(cfg, step):
    warm = cfg.get("warmup_steps", 0)
    if step <= warm and warm:
        return cfg["lr"] * step / warm
    if cfg["schedule"] == "linear":
        return cfg["lr"] * (cfg["steps"] - step + 1) / (cfg["steps"] - warm)
    return cfg["lr"]


def sequences(cfg):
    return cfg["batch"] * (cfg["G_distill"] or 1)


def rollout_seed(cfg, step, j):
    return cfg["rollout_seed"] + sequences(cfg) * (step - 1) + j


def verify_state(state, run, config, step, version):
    check(state["run"] == run and state["config"] == config, "checkpoint run/config")
    check(
        state["version"] == version and state["step"] == state["cursor"] == step,
        "checkpoint version/cursor",
    )
    check(
        state["schedule"]
        == dict(step=step, kind=config["schedule"], lr=rate(config, step)),
        "scheduler",
    )
    check(
        state["method"] == {"presentations": step * config["batch"]}
        and state["sampler"] == step,
        "method/sampler state",
    )


def trajectory_key(run, config, step, version, j, prompt):
    return digest(
        [
            run,
            config,
            step,
            version,
            j,
            prompt,
            rollout_seed(config, step, j),
        ]
    )
