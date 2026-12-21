from .common import check, digest


def verify_state(state, run, config, step, version):
    check(state["run"] == run and state["config"] == config, "checkpoint run/config")
    check(
        state["version"] == version and state["step"] == state["cursor"] == step,
        "checkpoint version/cursor",
    )
    check(
        state["schedule"] == dict(step=step, kind="constant", lr=config["lr"]),
        "scheduler",
    )
    check(
        state["method"] == {"presentations": step * 8} and state["sampler"] == step,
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
            config["rollout_seed"] + 8 * (step - 1) + j,
        ]
    )
