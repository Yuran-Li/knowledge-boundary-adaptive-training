"""Describe frozen batch-level contrasts. No token-level replication or re-selection."""

import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def load(path):
    with path.open() as source:
        return list(csv.DictReader(source))


def save(path, rows):
    with path.open("w") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    lock = json.loads((out / "selection.json").read_text())
    rows, paired, gpu = [], [], []
    for group in ("primary", "secondary"):
        batches = lock[group]
        steps = [b["step"] for b in batches]
        assert len(set(steps)) == len(steps) == 12
        source = batches[0]["source"]
        paths = [out / "vectors" / f"{source}-{s:03}" for s in steps]
        if not all((d / "joint.csv").is_file() for d in paths):
            if group == "primary":
                raise ValueError("incomplete primary")
            continue
        book = defaultdict(dict)
        for b, d in zip(batches, paths, strict=True):
            rc = json.loads((d / "receipt.json").read_text())
            assert (
                rc["step"] == b["step"]
                and rc["source"] == source
                and rc["updates"] == 0
            )
            assert rc["positions"]["G"] == b["G_tokens"]
            assert all(
                n == b["D_tokens"]
                for label, n in rc["positions"].items()
                if label != "G"
            )
            gpu.append(
                {
                    k: rc[k]
                    for k in [
                        "source",
                        "step",
                        "assignment",
                        "GPU",
                        "forwards",
                        "seconds",
                        "tokens_per_s",
                        "peak_bytes",
                        "updates",
                    ]
                }
            )
            for kind in ("geometry", "joint"):
                for r in load(d / (kind + ".csv")):
                    assert int(r["step"]) == b["step"] and r["source"] == source
                    key = (
                        r["method"],
                        r.get("scheme", "geometry"),
                        r.get("lam", ""),
                        r.get("equal", ""),
                    )
                    assert b["step"] not in book[key]
                    values = {
                        field: float(value)
                        for field, value in r.items()
                        if value
                        and field
                        not in {
                            "source",
                            "step",
                            "method",
                            "M",
                            "Z",
                            "state",
                            "scheme",
                            "lam",
                            "equal",
                        }
                    }
                    values["loss_G"] = rc["losses"]["G"]
                    values["loss_D"] = rc["losses"][r["method"]]
                    if kind == "joint":
                        values["both_descend"] = float(
                            values["adam_dG"] < 0 and values["adam_dD"] < 0
                        )
                        values["D_descends"] = float(values["adam_dD"] < 0)
                        values["G_descends"] = float(values["adam_dG"] < 0)
                        if "effective_lora" in values:
                            values["effective_ratio"] = (
                                values["effective_lora"] / values["base_effective"]
                            )
                    assert all(map(math.isfinite, values.values()))
                    book[key][b["step"]] = values
        assert len(book) == (130 if group == "primary" else 23)
        for (method, scheme, lam, equal), series in book.items():
            assert set(series) == set(steps)
            base = dict(
                source=source, method=method, scheme=scheme, lam=lam, equal=equal
            )
            comparators = []
            if method == "adaptive_f2":
                comparators.extend(
                    (x, scheme, lam, equal)
                    for x in (
                        "full_solution",
                        "full_dag",
                        "shared_static",
                        "shared_matched",
                    )
                )
            if scheme == "preserve_grpo":
                comparators.extend(
                    (method, x, lam, equal) for x in ("native_joint", "separate")
                )
            if scheme == "rescaled":
                comparators.append((method, "native_joint", lam, equal))
            for metric in series[steps[0]]:

                def describe(values):
                    return dict(
                        **base,
                        metric=metric,
                        n=len(values),
                        mean=statistics.mean(values),
                        median=statistics.median(values),
                        low=min(values),
                        low_step=steps[values.index(min(values))],
                        high=max(values),
                        high_step=steps[values.index(max(values))],
                        negative=sum(v < 0 for v in values),
                        positive=sum(v > 0 for v in values),
                    )

                points = [series[n][metric] for n in steps]
                rows.append(describe(points))
                for other in comparators:
                    vals = [series[n][metric] - book[other][n][metric] for n in steps]
                    paired.append(
                        dict(
                            **describe(vals),
                            minus_method=other[0],
                            minus_scheme=other[1],
                        )
                    )
    save(out / "gradient_summary.csv", rows)
    save(out / "paired_contrasts.csv", paired)
    save(out / "device_batches.csv", gpu)
    print(
        len(gpu),
        "sealed batches",
        len(rows),
        "summaries",
        len(paired),
        "paired contrasts",
    )


if __name__ == "__main__":
    assert __debug__
    summarize(Path(sys.argv[1]))
