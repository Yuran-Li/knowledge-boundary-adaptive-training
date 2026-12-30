"""Opt-in CPU replay only. No production dispatch or online workers."""

from pathlib import Path
import os, sys, json, argparse, random

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", required=True, choices=["grpo", "m1", "m1-f", "isdpo", "isdpo-kbat"]
    )
    parser.add_argument("--topology", choices=("4+4", "3+5"), default="4+4")
    parser.add_argument("--run", required=True)
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--backup", type=Path)
    parser.add_argument("--instance")
    parser.add_argument("--generation")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--through", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--suite", choices=["level1", "level2"], default="level1")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("CPU only; set CUDA_VISIBLE_DEVICES=''")
    import torch, numpy as np
    from research.source import inspect
    from src.kbat.unified.trainer import Trainer
    from src.kbat.unified.offline import Offline

    source = inspect(ROOT)["commit"]
    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    from src.kbat.unified.topology import ThreeFive

    from src.kbat.unified.replica import publication

    scope = publication(args.instance, args.generation)
    if scope and not args.backup:
        parser.error("publication requires a local --backup")
    service = (Offline if args.topology == "4+4" else ThreeFive)(
        mirror=(args.store, args.backup) if args.backup else None, scope=scope
    )
    if args.epochs != 1:
        service.profile = dict(service.profile, epochs=args.epochs)
    job = Trainer(args.method, args.run, source, args.store, service, args.suite)
    if scope:
        from src.kbat.common import digest

        identity = digest([scope, job.ident])
    result = job.run(args.through, args.resume)
    assert not torch.cuda.is_initialized()
    print(
        json.dumps(
            dict(
                result=result,
                publication_identity=identity if scope else None,
                events=service.events,
                mode="synthetic CPU",
                gpu="GPU_RUNTIME_PENDING",
            )
        )
    )


if __name__ == "__main__":
    main()
