"""Read a resolved plan or run exactly one synthetic CPU update. No job dispatch."""

import argparse, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=("grpo", "m1", "m1-f", "isdpo", "isdpo-kbat"), required=True
    )
    parser.add_argument(
        "--backend",
        choices=("baseline", "legacy_dynamic", "static_candidate"),
        required=True,
    )
    parser.add_argument(
        "--cpu-demo",
        action="store_true",
        help="one synthetic update for static I-SDPO only",
    )
    parser.add_argument("--parameters", action="store_true")
    args = parser.parse_args()
    if not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("use CUDA_VISIBLE_DEVICES='' and Python assertions")
    from research import source
    from research.scientific_config import resolve, provenance
    from src.kbat.science.recipes import I_METHODS
    from src.kbat.orchestration.state import STATIC, identity

    if (args.method not in I_METHODS) != (args.backend == "baseline"):
        parser.error("select baseline exactly for grpo, m1 and m1-f")
    recipe, plan = resolve(args.method)
    code = source.inspect(ROOT)
    run = identity(recipe, code["commit"]) | {"backend": args.backend}
    result = dict(
        identity=run,
        algorithm=recipe.describe(plan["recipe"]),
        order=plan["order"],
        operation="preview",
        runtime="GPU_RUNTIME_PENDING",
    )
    if args.parameters:
        result["parameters"] = list(provenance(plan))
    if args.cpu_demo:
        if args.backend != STATIC:
            parser.error("demo requires static_candidate")
        import torch
        from src.kbat.orchestration.simulation import Simulation, initial

        torch.set_num_threads(1)
        torch.manual_seed(42)
        demo = Simulation(recipe, plan)
        state = demo.run(code["commit"], *initial(plan["recipe"]))
        result.update(
            operation="synthetic_cpu_update",
            checkpoint=demo.packet["checksum"],
            observation=state,
        )
        assert not torch.cuda.is_initialized()
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
