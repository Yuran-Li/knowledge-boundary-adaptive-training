"""Small JSON overrides shared by CLI planning and execution."""

import os, re, sys, time
from pathlib import Path
from .common import ROOT, check, read, write, commit, js

TRAIN = dict(
    learning_rate=float,
    global_batch_size=int,
    epochs=int,
    max_steps=int,
    seed=int,
    weight_decay=float,
    max_grad_norm=float,
    warmup_steps=int,
    lr_scheduler=str,
    checkpoint_interval=int,
    train_gpus=int,
    rollout_gpus=int,
    group_size=int,
    rollout_seed=int,
    rollout_batch_size=int,
    top_k=int,
    guidance=str,
    method_id=str,
    dataset=str,
    max_prompt_length=int,
    lora_alpha=int,
)
DECODE = dict(temperature=float, top_p=float, max_new_tokens=int)
EVAL = dict(samples=int, cache_namespace=str, gpu_id=int)
COMMON = dict(run_name=str, output_dir=str)


def add_options(p):
    p.add_argument(
        "--config",
        type=Path,
        help="JSON overrides (snake_case); explicit CLI flags take precedence",
    )
    p.add_argument(
        "--initial",
        action="store_true",
        help="evaluate B0 without exporting a reference first",
    )
    p.add_argument(
        "--adapter", type=Path, help="adapter directory with training model.json"
    )
    p.add_argument("--benchmarks", nargs="+", help="one or more frozen benchmark views")
    for title, fields in [
        ("Plan / train / resume", TRAIN),
        ("B1 sampling or evaluation", DECODE),
        ("Evaluation", EVAL),
        ("Output", COMMON),
    ]:
        g = p.add_argument_group(title)
        for k, t in fields.items():
            g.add_argument(
                "--" + k.replace("_", "-"),
                type=t,
                help={
                    "global_batch_size": "distinct prompts per optimizer update",
                    "group_size": "student responses per prompt (B1 only)",
                    "seed": "training data shuffle seed, or tiny CPU seed",
                    "max_steps": "stop after min(epoch budget, max_steps)",
                    "output_dir": "parent directory inside the project runs/ tree",
                    "cache_namespace": "independent cache name under runs/integration/eval-cache (default: sealed + live)",
                    "gpu_id": "one assigned physical GPU for eval generation",
                    "samples": "first K frozen seeds per question",
                }.get(k, k),
            )


def identifier(value):
    check(
        isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", value),
        "invalid run or namespace identifier",
    )
    return value


def parse_options(a):
    training = a.action in ("plan", "train", "resume")
    evaluation = a.action == "eval"
    fields = (
        TRAIN | DECODE | COMMON
        if training
        else (
            EVAL | DECODE | COMMON
            if evaluation
            else {"seed": int} if a.action == "tiny" else {}
        )
    )
    raw = read(a.config) if a.config else {}
    check(
        isinstance(raw, dict) and (not a.config or training or evaluation),
        "expected a JSON options object",
    )
    if training:
        check(
            "recipe_sha" not in raw,
            "select a frozen recipe with --arm B1 or --arm B2, use --config for flat overrides",
        )
    if evaluation:
        check(
            "views" not in raw,
            "select a frozen recipe with --suite, use --config for flat overrides",
        )
    allowed = fields | (
        {"arm": str}
        if training
        else {"benchmarks": list, "suite": str} if evaluation else {}
    )
    cli = {
        k: v
        for k in TRAIN
        | DECODE
        | EVAL
        | COMMON
        | {"arm": str, "suite": str, "benchmarks": list}
        if (v := getattr(a, k)) is not None
    }
    opts = raw | cli
    for src in (raw, cli):
        for k, v in src.items():
            check(k in allowed, "unsupported option for " + a.action + ": " + k)
            t = allowed[k]
            check(
                type(v) == t or (t == float and type(v) == int),
                "wrong option type: " + k,
            )
            if t is str:
                check(v.strip(), "empty option: " + k)
    a.arm = opts.pop("arm", "B1")
    check(a.arm in ("B1", "B2"), "unknown training arm")
    a.benchmarks = opts.pop("benchmarks", None)
    a.suite = opts.pop("suite", "formal400")
    check(
        not (a.benchmarks is not None and ("suite" in raw or "suite" in cli)),
        "choose --suite or --benchmarks",
    )
    check(not a.delta or training, "--delta requires a training plan")
    check(not a.parent or training, "--parent requires a training plan")
    check(
        evaluation
        or not any(
            [
                a.models,
                a.adapter,
                a.initial,
                a.approval,
                a.limit is not None,
                a.prefix,
                a.sandbox,
                a.evidence_dir,
                a.mode,
            ]
        ),
        "evaluation options require eval",
    )
    a.mode = a.mode or "plan"
    if a.run is not None:
        identifier(a.run)
    if "run_name" in opts:
        identifier(opts["run_name"])
    if a.action == "tiny":
        a.seed = opts.get("seed", 42)
    check(not a.run or training or evaluation, "--run requires training or eval")
    check(
        not (a.out and a.out.exists() and a.action not in ("export", "tiny")),
        "--out already exists",
    )
    if a.smoke:
        check(
            not (
                set(opts)
                - {"train_gpus", "rollout_gpus", "run_name", "output_dir", "gpu_id"}
            ),
            "smoke uses the frozen recipe",
        )
    check(not a.name or a.action == "tiny", "use --run-name for an experiment")
    a.options = opts
    a.raw = raw
    a.cli = cli
    check(
        a.action in ("export", "eval") or not a.expect,
        "--expect requires export or eval",
    )
    check(
        not a.approval or a.mode in ("generate", "resume", "register"),
        "--approval requires generate, resume or register",
    )
    check(
        not a.prefix or a.mode in ("score", "report", "plan"),
        "--prefix is for cached evaluation",
    )
    check(
        not (a.smoke and a.benchmarks is not None),
        "smoke requires its own fixed benchmarks",
    )
    check(
        not a.approved_gpu
        or a.action in ("train", "resume")
        or (evaluation and a.mode in ("generate", "resume")),
        "GPU authorization on a CPU command",
    )


def output_root(options, kind):
    root = Path(options.get("output_dir", "runs/" + kind))
    if not root.is_absolute():
        root = ROOT / root
    check(
        (ROOT / "runs") in root.resolve().parents and root.absolute() == root.resolve(),
        "output-dir must be inside runs/ without symlinks",
    )
    return root


def record(dest, a, config):
    """Start a new invocation only after exclusive creation or resume validation."""
    stamp = str(time.time_ns())
    meta = dict(
        run=dest.name,
        name=a.options.get("run_name", dest.name),
        code=commit(),
        command=[sys.executable, "-IB", *sys.argv],
        original_argv=sys.orig_argv,
        cwd=os.getcwd(),
        action=a.action,
        mode=a.mode if a.action == "eval" else None,
        config_file=a.raw,
        cli=a.cli,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        resolved=config,
    )
    if a.action in ("train", "resume"):
        meta["recipe"] = read(ROOT / f"configs/train/{a.arm}.json")
    import importlib.metadata as metadata

    meta["environment"] = {
        "python": sys.version,
        "packages": {
            name: metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "peft",
                "safetensors",
                "vllm",
                "numpy",
                "tokenizers",
            )
        },
    }
    if a.config:
        meta["file_text"] = a.config.read_text()
    if a.delta:
        meta["delta_text"] = a.delta.read_text()
    if a.approval:
        meta["approval"] = read(a.approval)
    write(dest / ("invocation-" + stamp + ".json"), meta, True)
    a.status_dir = dest
    status(a, "running")


def status(a, state, error=None):
    if hasattr(a, "status_dir"):
        event = dict(state=state, time_ns=time.time_ns(), error=error)
        write(a.status_dir / "status.json", event)
        with (a.status_dir / "events.jsonl").open("a") as f:
            print(js(event), file=f)
