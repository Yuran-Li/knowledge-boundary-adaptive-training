"""Only local third-party distributions. Each invocation has its own module graph."""

import json, resource, sys, os
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.kbat.common import check


def main():
    resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (50, 55))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    dep, b = sys.argv[1:]
    check(
        os.environ["CUDA_VISIBLE_DEVICES"] == ""
        and Path(dep)
        == root / "third_party" / ("mv080" if b == "Verified400" else "mv090"),
        "scoring environment",
    )
    sys.path.insert(0, dep)
    import math_verify

    check(Path(math_verify.__file__).is_relative_to(dep), "math_verify origin")
    rows = json.load(sys.stdin)
    if b == "Verified400":
        from src.kbat.evaluation.verified import inside

        out = inside(
            [
                (dict(verified_gold=g[0], aliases=g[1], problem=q), dict(text=t, eos=e))
                for g, q, t, e in rows
            ]
        )
        for v in out:
            if v["review"]:
                v.update(status="pending_review", correct=None)
    elif b == "Legacy":
        from src.graders.math_grade import _WORKER
        import subprocess

        items = [
            dict(
                gold=g[0],
                prediction=t,
                source="trace",
                truncated=not e,
                answer_type=(g[1] or {}).get("answer_type"),
            )
            for g, q, t, e in rows
        ]
        worker = "import sys; sys.path.insert(0," + repr(dep) + ")\n" + _WORKER
        proc = subprocess.run(
            [sys.executable, "-IB", "-c", worker],
            input=json.dumps(
                dict(op="grade", items=items, parsing_timeout=5, verify_timeout=5)
            ),
            capture_output=True,
            check=True,
            text=True,
        )
        out = [
            dict(
                correct=v.get("is_correct", v.get("math_correct")),
                parsed=v.get("pred_parsed", False),
                status=v.get("grading_status", v.get("status")),
            )
            for v in json.loads(proc.stdout)["results"]
        ]
    else:
        from src.kbat.evaluation.external import grade

        out = [grade(b, g, t) for g, q, t, e in rows]
    print(json.dumps(out))


if __name__ == "__main__":
    main()
