"""Public 1024 protocol namespace of scripts/kbat.py."""

import argparse
from pathlib import Path
from ..common import check, js
from .core import MODELS, METHODS, SUITES, integrity, plan, cfg, private, diff


def current(args):
    if not args or args[0] in ("-h", "--help", "data", "models", "verify", "diff"):
        return True
    if args[0] not in ("train", "eval", "export", "plan", "resume"):
        return False
    return len(args) == 1 or any(
        v.split("=")[0]
        in (
            "--model",
            "--method",
            "--model-manifest",
            "--plan",
            "--execute",
            "--cache-only",
            "--no-rescore",
            "--run-id",
            "--resume",
            "--help",
            "-h",
        )
        or v.split("=")[-1] in SUITES
        for v in args[1:]
    )


def parser():
    p = argparse.ArgumentParser(
        description="KBAT 1024 v1 · offline by default. Historical v1.1 commands: legacy --help",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="action", required=True)

    def command(name, help):
        return sub.add_parser(name, help=help, allow_abbrev=False)

    d = command("data", "fixed membership and lock verification")
    d.add_argument("op", choices=("list", "verify"))
    d.add_argument("--suite", choices=["all"], default="all")

    def select(a):
        a.add_argument("--model", choices=MODELS, required=True)

    select(command("diff", "compare the three resolved recipes"))
    m = command("models", "sealed registry, exact IDs only")
    m.add_argument("op", choices=["list"])
    m.add_argument("--model", choices=MODELS)
    e = command("export", "export a signed-off base or final checkpoint")
    select(e)
    e.add_argument("--method", choices=("initial", *METHODS), required=True)
    e.add_argument("--run-id", required=True)
    e.add_argument("--out", type=Path, required=True)
    t = command("train", "plan, inspect, launch or resume a fixed baseline")
    select(t)
    t.add_argument("--method", choices=METHODS, required=True)
    t.add_argument("--run-id")
    v = command("eval", "plan or aggregate an exported manifest")
    v.add_argument("--model-manifest", type=Path, nargs="+", required=True)
    v.add_argument("--suite", choices=SUITES, required=True)
    v.add_argument("--no-rescore", action="store_true")
    for c in (t, v):
        mode = c.add_mutually_exclusive_group()
        for key in ("plan", "status", "resume", "execute", "cache-only"):
            mode.add_argument("--" + key, action="store_const", const=key, dest="mode")
        c.set_defaults(mode="plan")
        c.add_argument("--approved-gpu", action="store_true")
    command("verify", "isolated end-to-end CPU regression").add_argument(
        "--cpu", action="store_true", required=True
    )
    return p


def main(args):
    p = parser()
    if not args:
        p.print_help()
        return
    flags = [v.split("=", 1)[0] for v in args if v.startswith("--")]
    check(len(flags) == len(set(flags)), "duplicate options are not overrides")
    a = p.parse_args(args)
    if a.action == "verify":
        from .verify import run

        return run()
    integrity()
    if a.action == "data":
        if a.op == "list":
            result = dict(
                root=str(private()),
                train=cfg("common")["dataset"],
                suites={s: cfg(s) for s in SUITES},
            )
        else:
            from .replay import check_data

            result = check_data()
    elif a.action == "models":
        result = {
            m: dict(
                run_id=cfg(m)["run"],
                methods=["initial", *METHODS],
                base=cfg(m)["base"]["id"],
            )
            for m in MODELS
            if not a.model or a.model == m
        }
    elif a.action == "export":
        from .models import export

        result = export(a.model, a.method, a.run_id, a.out)
    elif a.action == "diff":
        result = diff(a.model)
    else:
        execute = a.mode in ("execute", "resume")
        check(
            execute == a.approved_gpu,
            "execution requires --approved-gpu with --execute or --resume",
        )
        if a.action == "train":
            check(not execute or a.run_id, "execution requires a new --run-id")
            result = plan(a.model, a.method, a.run_id)
            if execute:
                from .execution import execute

                result = execute(result, a.mode == "resume")
            elif a.mode == "status":
                from .execution import status

                result = status(result)
            elif a.mode == "cache-only":
                check(
                    result["mode"] == "sealed",
                    "only signed-off histories support --cache-only",
                )
                from .replay import replay

                result = replay(a.model)["arms"][a.method]
        else:
            check(not execute or not a.no_rescore, "cannot execute with --no-rescore")
            from .evaluation import evaluate

            result = evaluate(a.model_manifest, a.suite, a.mode, a.approved_gpu)
    print(js(result))
