import sys, os, argparse, re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))


# vLLM spawns its own engine from this entry point. Apply the same compatibility
# shims there as in the frontend, before the first tokenizer or LoRA lookup.
if __name__ == "__mp_main__" and os.environ.get("KBAT_ENGINE_CHILD") == "1":
    from src.kbat.engine import compatibility

    compatibility()


def main():
    from src.kbat.common import ROOT, check, read, write, js

    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=[
            "plan",
            "audit",
            "export",
            "tiny",
            "train",
            "resume",
            "eval",
            "versions",
        ],
    )
    p.add_argument("--arm", choices=["B1", "B2"], default="B1")
    p.add_argument("--delta", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--name")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parent", type=Path)
    p.add_argument("--run")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="fixed 2+1 updates or isolated 12-question evaluation",
    )
    p.add_argument("--approved-gpu", action="store_true")
    p.add_argument("--models", type=Path, nargs="+")
    p.add_argument("--suite", default="formal400")
    p.add_argument("--expect", nargs="+", choices=["B0", "B1", "B2", "O461"])
    p.add_argument(
        "--mode",
        choices=["plan", "report", "verify", "score", "generate", "resume", "register"],
        default="plan",
    )
    p.add_argument("--limit", type=int)
    p.add_argument("--approval", type=Path)
    p.add_argument("--prefix", type=int, choices=[4096, 8192])
    p.add_argument("--sandbox", type=Path)
    p.add_argument("--evidence-dir", type=Path)
    a = p.parse_args()
    if a.smoke:
        check(
            a.action in ("plan", "train", "resume", "eval") and not a.parent,
            "smoke scope",
        )
    gpu = a.action in ("train", "resume") or (
        a.action == "eval" and a.mode in ("generate", "resume")
    )
    if gpu:
        check(
            a.approved_gpu and a.run and __debug__,
            "explicit GPU authorization and run id required",
        )
    else:
        os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1"
    )
    if a.run:
        check(re.fullmatch("[a-zA-Z0-9][a-zA-Z0-9_.-]*", a.run), "run id")
    if a.action in ("versions", "eval"):
        from src.kbat.evaluation.runner import evaluate

        result = evaluate(a)
    else:
        from src.kbat.train import plan, audit, historical, tiny, diff_markdown

        if a.action == "export":
            check(a.out, "--out required")
            result = {
                k: historical(k, a.out / (k + ".json"))
                for k in (a.expect or ["B0", "B1", "B2"])
            }
        elif a.action == "tiny":
            check(
                a.out
                and a.name
                and (ROOT / "runs/integration") in a.out.resolve().parents,
                "isolated tiny output",
            )
            result = tiny(a.out, a.name, a.seed)
        elif a.action == "audit":
            result = audit()
        else:
            result = plan(a.arm, read(a.delta) if a.delta else None)
            if a.smoke:
                check(not result["logical"], "smoke only permits topology changes")
                result["smoke"] = {"pause": 2, "end": 3}
            if a.parent:
                from src.kbat.handoff import consume

                result["parent"] = consume(a.parent)["weight_id"]
            if a.action == "plan" and a.out:
                write(a.out.with_suffix(".diff.md"), diff_markdown(result), True)
            if gpu:
                from src.kbat.runtime import launch

                result = launch(result, a.run, a.action == "resume", a.parent)
    if a.out and a.action not in ("export", "tiny"):
        write(a.out, result, True)
    print(js(result))


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        print("KBAT:", error, file=sys.stderr)
        sys.exit(2)
