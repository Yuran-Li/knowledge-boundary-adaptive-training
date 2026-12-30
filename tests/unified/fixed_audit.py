"""Independently rebuild all 96 G3 views from immutable raw tokens on CPU."""

import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.kbat.baseline import core, live, stats
from src.kbat.baseline.evaluation import view_key, score_identity
from src.kbat.common import check, read, sha, digest, local
from src.kbat.unified.evaluation import fixed_slots, requests, cached, cache_root


def audit(root):
    doc = read(root / "model.json")
    check(
        doc["identity"]["runtime"]["purpose"] == "acceptance-g3-fixed-v1",
        "not a G3 model",
    )
    tasks = fixed_slots(requests(doc))
    keys = [t["key"] for t in tasks]
    (receipt,) = (root / "prefix").glob("*.json")
    p = read(receipt)
    check(
        receipt.stem == digest(p)
        and p["status"] == "INCOMPLETE"
        and p["sample_complete"]
        and p["selection"] == "g3-fixed-v1"
        and p["through"] == 48
        and p["total"] == 24048
        and p["views"] == 96
        and p["model"] == digest(doc)
        and p["keys"] == digest(keys)
        and p["cache"] == cache_root(root, keys)
        and {f.stem for f in (root / "evaluation/cache").glob("*.json")} == set(keys)
        and not (root / "evaluation/manifest.json").exists(),
        "scope or receipt",
    )
    for f, h in doc["files"].items():
        check(sha(local(Path(doc["adapter_path"]), f)) == h, "adapter drift")
    tok = core.tokenizer(core.Q)
    refs = read(core.asset("level2/targets.json"))
    rows, inputs = [], {False: [], True: []}
    for t in tasks:
        u, k, rule = t["id"], t["key"], t["scorer"]
        pair = cached(root, k)
        content = read(root / "evaluation/cache" / (k + ".json"))["body"]["content"]
        ids = json.loads(content)["token_ids"]
        target = live.target_for(u, refs[u])
        for cap in (4096, 8192):
            item = pair[cap]
            r = item["row"]
            text, eos, held = live.prefix(core.Q, tok, ids, cap)
            visible = digest(
                [
                    digest(ids[:cap]),
                    eos,
                    held,
                    digest(text.encode()),
                    digest(target),
                    rule,
                ]
            )
            check(
                item["rule"] == rule
                and r["score_key"] == score_identity(view_key(r), target, rule)
                and (r["bench"], r["id"], r["draw"], r["seed"], r["arm"])
                == (t["bench"], u, t["draw"], t["request"]["seed"], doc["method_id"])
                and (r["visible"], r["held"], r["eos"], r["tokens"], r["truncated"])
                == (visible, held, eos, min(cap, len(ids)), not eos),
                "incorrect view",
            )
            inputs[u in live.references()].append(([t["bench"], target, text, eos], r))
            rows.append(r)
    check(digest(rows) == p["rows"], "published rows")
    with tempfile.TemporaryDirectory() as tmp:
        for new, group in inputs.items():
            for i in range(0, len(group), 16):
                batch = group[i : i + 16]
                scores = live.attempts([x for x, _ in batch], new, Path(tmp))
                for (_, r), score in zip(batch, scores, strict=True):
                    check(
                        all(
                            r[key] == v for key, v in score.items() if key != "attempt"
                        ),
                        "independent score disagreement",
                    )
    spec = doc["spec"] | dict(benchmarks={b: [1, 8] for b in doc["spec"]["benchmarks"]})
    summary, _ = stats.aggregate(rows, spec)
    check(len(summary) == 12, "coverage")
    for s in summary:
        values = [
            r["correct"]
            for r in rows
            if (r["bench"], r["budget"]) == (s["bench"], s["budget"])
        ]
        check(
            s["unknown"] == values.count(None)
            and len(values) == 8
            and s["Avg"] == (None if None in values else 100 * sum(values) / 8),
            "manual counts",
        )
    return dict(
        receipt=receipt.stem,
        student=doc["weight_id"],
        views=len(rows),
        summary=summary,
        status="CPU_PASS",
    )


if __name__ == "__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU only")
    print(json.dumps(audit(Path(sys.argv[1])), allow_nan=False))
