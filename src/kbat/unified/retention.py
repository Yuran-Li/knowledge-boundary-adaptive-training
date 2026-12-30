"""Versioned unified checkpoint projection. No retention policy is inferred from old files."""

import math
import re
from . import epochs

from ..common import check, digest, read, sha, local

SCHEMA = "kbat.retained/1"
WEIGHT = "adapter_model.safetensors"


def policy(x):
    check(
        isinstance(x, dict) and x.get("policy") in ("full", "rolling", "milestone"),
        "checkpoint policy",
    )
    allowed = {"policy", "best", "sftp_reader", "lab_public_key"}
    if "sftp_reader" in x:
        check(
            x["sftp_reader"] == "kbatpull",
            "only the dedicated jailed reader is supported",
        )
    if "lab_public_key" in x:
        check(
            not x.get("local_only")
            and re.fullmatch("[0-9a-f]{64}", x["lab_public_key"]),
            "Lab key",
        )
    if x["policy"] != "full":
        allowed.update(
            (
                "keep_last",
                "lab_keep_last",
                "lab_public_key",
                "local_only",
                "collect_on_commit",
            )
        )
        for k in ("keep_last", "lab_keep_last"):
            check(type(x.get(k, 2)) is int and 1 <= x.get(k, 2) <= 64, k)
        check(type(x.get("local_only", False)) is bool, "local_only")
        check(type(x.get("collect_on_commit", False)) is bool, "collect_on_commit")
        if x.get("collect_on_commit"):
            check(
                x.get("local_only") or x.get("lab_public_key"),
                "collection requires a pinned Lab key or a strictly local run",
            )
            check(
                x.get("keep_last", 2) >= 2 and x.get("lab_keep_last", 2) >= 2,
                "automatic retention requires two recovery points",
            )
    if x["policy"] == "milestone":
        allowed.update(("steps", "every", "weights_only"))
        check(x.get("steps") or x.get("every"), "empty milestone")
        check(
            type(x.get("weights_only", True)) is bool
            and type(x.get("steps", [])) is list,
            "milestone schema",
        )
        for i in x.get("steps", []) + ([x["every"]] if "every" in x else []):
            check(type(i) is int and 1 <= i, "milestone step")
    if "best" in x:
        b = x["best"]
        check(
            isinstance(b, dict)
            and set(b) == {"split", "dataset_sha256", "metric", "direction"}
            and b["split"] == "validation"
            and re.fullmatch("[a-f0-9]{64}", b["dataset_sha256"])
            and re.fullmatch("[a-zA-Z0-9_.-]+", b["metric"])
            and b["direction"] in ("min", "max"),
            "independent validation required",
        )
    check(set(x) <= allowed, "unknown or incompatible checkpoint option")
    return x


def config(ident):
    x = ident.get("runtime", {}).get("checkpoint")
    if x is not None:
        check(
            ident["runtime_identity"] == digest(ident["runtime"]),
            "checkpoint identity changed",
        )
        return policy(x)
    return {"policy": "full"}


def sparse(ident):
    return config(ident)["policy"] != "full"


def tensor(path):
    return bool(
        re.fullmatch(
            r"step-\d{3,}/state\.pt|online/step-\d{3,}/adapter_model\.safetensors", path
        )
    )


def weight(i):
    return f"online/step-{i+1:03}/{WEIGHT}"


def state(i):
    return f"step-{i:03}/state.pt"


def epoch_export(ident, step):
    c = config(ident)
    return (
        c["policy"] == "milestone"
        and step > 0
        and step % epochs.BATCHES == 0
        and epochs.BATCHES < epochs.total(ident)
        and step <= epochs.total(ident)
    )


def selection(ident, n, metrics):
    c = config(ident)
    check(1 <= n <= epochs.total(ident), "retention cursor")
    states = {n}
    adapters = {n}
    if c["policy"] == "full":
        states.update(range(1, n + 1))
        adapters.update(range(0, n + 1))
    elif c["policy"] == "milestone":
        marked = {i for i in c.get("steps", []) if i <= n}
        if "every" in c:
            marked.update(range(c["every"], n + 1, c["every"]))
        if epochs.total(ident) > epochs.BATCHES:
            marked.update(range(epochs.BATCHES, n + 1, epochs.BATCHES))
        adapters.update(marked)
        if not c.get("weights_only", True):
            states.update(marked)
    best = None
    if "best" in c:
        b = c["best"]
        check(
            set(metrics) <= {str(i) for i in range(1, n + 1)},
            "invalid validation observations",
        )
        if n == epochs.total(ident):
            check(metrics, "no independent validation observed")
        for value in metrics.values():
            check(
                type(value) in (float, int) and math.isfinite(value),
                "invalid validation metric",
            )
        pick = max if b["direction"] == "max" else min
        if metrics:
            i = pick(sorted(map(int, metrics)), key=lambda i: metrics[str(i)])
            best = dict(
                step=i, value=metrics[str(i)], config=digest(b), metric=b["metric"]
            )
            adapters.add(i)
    else:
        check(not metrics, "unsolicited validation")
    return dict(
        schema=SCHEMA,
        states=sorted(states),
        adapters=sorted(adapters),
        best=best,
        metrics=metrics,
    )


def describe(root, m):
    ident = m["identity"]
    c = config(ident)
    if "checkpoint" not in ident.get("runtime", {}):
        return
    n = m["generation"]
    metrics = {}
    if "best" in c:
        for i in range(1, n + 1):
            path = local(root, f"validation-{i:03}.json")
            if not path.exists():
                continue
            row = read(path)
            rec = read(local(root, f"step-{i:03}/commit.json"))
            check(
                row
                == dict(
                    step=i,
                    config=digest(c["best"]),
                    identity=digest(ident),
                    student=rec["version"],
                    value=row["value"],
                ),
                "foreign validation result",
            )
            metrics[str(i)] = row["value"]
    m["retention"] = selection(ident, n, metrics)
    m["objects"] = objects(m)


def layout(m):
    i = m["identity"]
    if "checkpoint" not in i.get("runtime", {}):
        check("retention" not in m, "unbound checkpoint policy")
        return None
    desc = m["retention"]
    check(
        desc == selection(i, m["generation"], desc["metrics"]),
        "invalid retention manifest",
    )
    return desc


def objects(m):
    desc = layout(m)
    return [
        f"step-{i:03}/{name}"
        for i in range(1, m["generation"] + 1)
        for name in ("commit.json", "state.pt")
        if name == "commit.json" or not desc or i in desc["states"]
    ]


def keep(m, path):
    if not tensor(path) or not sparse(m["identity"]):
        return True
    a = layout(m)
    return path in m["objects"] or path in {weight(i) for i in a["adapters"]}


def projected(m, files):
    return {k: v for k, v in files.items() if keep(m, k)}


def extends(old, new):
    a, b = old["manifest"], new["manifest"]
    return (
        a["identity"] == b["identity"]
        and a["generation"] <= b["generation"]
        and (a["generation"] < b["generation"] or a["head"] == b["head"])
        and all(
            new["files"].get(k) == h or (k not in new["files"] and not keep(b, k))
            for k, h in old["files"].items()
        )
        and all(
            b.get("retention", {}).get("metrics", {}).get(k) == v
            for k, v in a.get("retention", {}).get("metrics", {}).items()
        )
    )


def evidence_weight(root, step, expected):
    """For explicitly retired historical adapters only, audit the chained transaction.
    Never report a byte or numerical replay check for such a step.
    """
    name = weight(step)
    path = local(root, name)
    check(not path.is_symlink(), "indirect adapter")
    if path.exists():
        return sha(path)
    m = read(local(root, "recovery.json"))
    check(0 <= step < m["generation"] and not keep(m, name), "missing required adapter")
    if step:
        check(
            read(local(root, f"step-{step:03}/commit.json"))["evidence"]["adapter"]
            == expected,
            "previous adapter transaction",
        )
    return expected
