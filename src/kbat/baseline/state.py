from ..common import check, digest


def schedule(config, step):
    total = config["steps"]
    check(total == 64 and 0 <= step <= total, "schedule cursor")
    return dict(step=step, kind="linear", lr=config["lr"] * (total - step) / total)


def verify_state(state, run, config, step, version):
    if config.get("steps") == 64:
        check(0 <= state["updates"] <= step, "update cursor")
    check(state["run"] == run and state["config"] == config, "checkpoint run/config")
    check(
        state["version"] == version and state["step"] == state["cursor"] == step,
        "checkpoint version/cursor",
    )
    check(
        state["schedule"] == schedule(config, state.get("updates", step)),
        "scheduler",
    )
    check(
        state["method"] == dict(presentations=16 * step) and state["sampler"] == step,
        "method/sampler state",
    )


def trajectory_key(run, config, step, version, j, prompt):
    return digest(
        [
            config["behavior"],
            step,
            version,
            j,
            prompt,
            config["rollout_seed"] + 128 * (step - 1) + j,
        ]
    )
