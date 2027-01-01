"""Unified Qwen candidate. Plan is CPU-only. Devices require an explicit subcommand and opt-in."""

from pathlib import Path
import argparse, sys, os, json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == "__mp_main__" and os.getenv("KBAT_ENGINE_CHILD") == "1":
    from src.kbat.engine import compatibility

    compatibility()


def main():
    from research.source import inspect
    from src.kbat.unified import launch, replica
    from src.kbat.common import check

    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    subs.add_parser("points").add_argument("--backup", type=Path, required=True)
    pause = subs.add_parser("pause", allow_abbrev=False)
    pause.add_argument("--store", type=Path, required=True)
    pause.add_argument("--run", required=True)
    pause.add_argument("--request", required=True, action="store_true")
    subs.add_parser("compare").add_argument(
        "--stores", type=Path, nargs="+", required=True
    )
    for action in ("plan", "train", "restore", "eval"):
        p = subs.add_parser(action)
        if action != "restore":
            if action in ("plan", "eval"):
                p.add_argument(
                    "--g3-fixed",
                    action="store_true",
                    help="isolated Level 2 acceptance only: six fixed questions x eight draws",
                )
            p.add_argument("--telemetry", action="store_true")
        if action != "plan":
            p.add_argument("--store", required=action != "train", type=Path)
        if action in ("train", "restore"):
            p.add_argument("--backup", required=action != "train", type=Path)
        if action in ("train", "eval"):
            p.add_argument(
                "--fresh-compile-cache",
                action="store_true",
                help="isolate failed vLLM/Triton cache on an explicit new attempt",
            )
            p.add_argument("--timeout-seconds", type=int, required=True)
            p.add_argument(
                "--ledger",
                type=Path,
                help="optional private local state directory shared by runs",
            )
            p.add_argument(
                "--retired-point",
                help="explicitly attest old writer fenced at this point",
            )
            p.add_argument(
                "--accept-gap-through",
                type=int,
                help="explicit lost-host replay risk through this batch at a Lab-verified point",
            )
            mode = p.add_mutually_exclusive_group(required=True)
            mode.add_argument("--execute", action="store_true")
            if action == "train":
                mode.add_argument(
                    "--offline-preflight",
                    action="store_true",
                    help="reserve fresh run and validate storage, history and locks, no devices",
                )
                p.add_argument(
                    "--preflight-only",
                    action="store_true",
                    help="stop after device admission",
                )
        if action in ("plan", "train"):
            from src.kbat.unified.balance import POLICIES, ROLLOUT_ORDERS

            p.add_argument("--online-f2-config", type=Path)
            p.add_argument("--platform", choices=("lab", "vast"), default="lab")
            p.add_argument(
                "--hybrid",
                action="store_true",
                help="share eight GPUs between rollout and training (requires weighted placement)",
            )
            p.add_argument("--placement", choices=POLICIES, default="original")
            p.add_argument(
                "--rollout-order",
                choices=ROLLOUT_ORDERS,
                default="original",
                help="length prioritizes predicted long training requests within each engine",
            )
            p.add_argument("--wave", type=int, choices=(16, 17, 18), default=16)
            p.add_argument("--host", action="store_true")
            p.add_argument("--pipeline", action="store_true")
            p.add_argument(
                "--method", choices=launch.METHODS, required=action == "train"
            )
            p.add_argument("--run", required=action == "train", default="preview")
            p.add_argument("--suite", choices=launch.core.SUITES, default="level1")
            p.add_argument(
                "--checkpoint-config",
                type=Path,
                help="opt-in unified checkpoint policy JSON",
            )
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument(
                "--through", type=int, help="global batch prefix, default all epochs"
            )
        if action == "restore":
            p.add_argument(
                "--point",
                help="exact retained index for isolated recovery, no replay authorization",
            )
            p.add_argument(
                "--previous-if-corrupt",
                action="store_true",
                help="require an intact latest receipt and exactly one corrupt final state",
            )
        if action in ("plan", "train", "eval"):
            p.add_argument("--instance")
            p.add_argument("--generation")
        if action in ("plan", "eval"):
            p.add_argument(
                "--model-manifest",
                type=Path,
                help="sealed Student model.json for independent Level 1 or Level 2",
            )
        if action == "eval":
            p.add_argument("--suite", choices=launch.core.SUITES)
            p.add_argument("--platform", choices=("lab", "vast"), default="lab")
            p.add_argument("--backup", type=Path, required=True)
            p.add_argument("--through-slots", type=int)
            p.add_argument("--eval-gpus", type=int, choices=range(1, 9), default=1)
        if action == "train":
            p.add_argument("--work-root", type=Path)
            p.add_argument(
                "--work-kind", choices=("runs", "dev", "validation"), default="runs"
            )
            p.add_argument("--reuse-only", action="store_true")
            p.add_argument("--ack-dropout-drift", action="store_true")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--history", type=Path)
            p.add_argument("--isd-layer", type=Path)
    a = parser.parse_args()
    if a.action in ("plan", "train"):
        from src.kbat.unified.epochs import batches

        if a.epochs < 1:
            parser.error("--epochs must be positive")
        end = batches(a.epochs)
        if a.through is None:
            a.through = end
        if not 1 <= a.through <= end:
            parser.error("--through outside training plan")
        if getattr(a, "model_manifest", None) and a.epochs != 1:
            parser.error("external evaluation derives epochs from the model")
        if (
            getattr(a, "accept_gap_through", None) is not None
            and not 1 <= a.accept_gap_through <= end
        ):
            parser.error("invalid recovery bound")
    if getattr(a, "checkpoint_config", None):
        from research.journal import get, direct
        from src.kbat.unified.retention import policy

        a.checkpoint = policy(get(direct(a.checkpoint_config.absolute())))
    os.umask(0o077)
    check(__debug__, "assertions required")
    source = inspect(ROOT)["commit"]
    if getattr(a, "online_f2_config", None):
        from src.kbat.online_f2.branch import from_file

        check(a.method and not getattr(a, "model_manifest", None), "online training plan")
        from_file(a, a.online_f2_config)
    if a.action in ("plan", "train", "eval"):
        a.scope = replica.publication(a.instance, a.generation)
        if a.action == "eval":
            check(
                bool(a.scope) and bool(a.backup),
                "provide backup with both publication labels",
            )
    if a.action == "train":
        from research.layout import base, paths

        if getattr(a, "checkpoint", {}).get("sftp_reader"):
            from research.journal import name

            check(
                a.scope and a.platform == "vast",
                "jailed backup needs instance and generation on Vast",
            )
            jail = Path("/workspace/kbat-pull") / name(a.run) / name(a.generation)
            check(not a.backup or a.backup == jail, "wrong jailed mirror")
            a.backup = jail
        if not a.store or not a.backup:
            managed = paths(
                base(a.platform, a.work_root),
                a.run,
                a.generation or "g0",
                kind=a.work_kind,
            )
            a.store = a.store or managed["store"]
            a.backup = a.backup or managed["backup"]
    if a.action in ("train", "eval") and not a.ledger:
        from research.layout import base

        legacy = ROOT / "runs/candidate-local"
        a.ledger = (
            legacy
            if legacy.exists()
            else base(a.platform, getattr(a, "work_root", None)) / "runs/.ledger"
        )
    if a.action == "eval":
        check(
            bool(a.model_manifest) == bool(a.suite),
            "use --model-manifest with --suite level1 or level2",
        )
    if getattr(a, "g3_fixed", False):
        check(
            a.model_manifest
            and a.suite == "level2"
            and getattr(a, "through_slots", None) is None,
            "G3 requires independent Level 2 Student and no prefix",
        )
    if a.action == "plan":
        if a.model_manifest:
            check(not a.method, "evaluation method comes from the manifest")
            doc = launch.external_student(a, source)
            tasks = launch.requests(doc)
            if a.g3_fixed:
                tasks = launch.fixed_slots(tasks)
            result = dict(
                method=doc["identity"]["method"],
                weight_id=doc["weight_id"],
                suite=doc["suite"],
                evaluation=doc["spec"],
                engine=doc["engine"],
                slots=len(tasks),
                views=2 * len(tasks),
                gpu="GPU_RUNTIME_PENDING",
            )
        else:
            result = [
                launch.preview(a, source, m)
                for m in ([a.method] if a.method else launch.METHODS)
            ]
    elif a.action == "train" and a.offline_preflight:
        check(
            not (
                a.resume or a.preflight_only or a.retired_point or a.accept_gap_through
            ),
            "offline preflight reserves a fresh run only",
        )
        result = launch.train(a, source)
    elif a.action == "points":
        result = replica.retained(a.backup)
    elif a.action == "pause":
        result = launch.pause(a.store, a.run, source)
    elif a.action == "compare":
        from src.kbat.unified.paired import reports

        result = reports(a.stores)
    elif a.action == "restore":
        result = replica.restore(
            a.backup, a.store, previous_if_corrupt=a.previous_if_corrupt, point=a.point
        )
    else:
        ids = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        independent = a.action == "eval" and a.model_manifest
        width = a.eval_gpus if independent else 8
        check(
            a.execute
            and width <= len(ids) == len(set(ids)) <= 8
            and all(i.isascii() and i.isdecimal() and str(int(i)) == i for i in ids),
            (
                "assign 1-8 distinct GPU indices covering --eval-gpus"
                if independent
                else "eight explicitly assigned GPUs"
            ),
        )
        if independent:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(ids[:width])
        result = (
            launch.train(a, source)
            if a.action == "train"
            else launch.evaluate(a, source)
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    if sys.argv[1:2] in (["train"], ["eval"]) and not set(sys.argv[1:]).intersection(
        {"--help", "-h"}
    ):
        from src.kbat.unified.supervision import start

        limits = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        limits.add_argument("--timeout-seconds", type=int, required=True)
        start(limits.parse_known_args()[0].timeout_seconds)
    main()
